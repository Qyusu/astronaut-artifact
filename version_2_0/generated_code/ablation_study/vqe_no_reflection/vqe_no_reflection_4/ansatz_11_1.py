from typing import cast, Dict, List, Optional, Sequence, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 deprecation warnings arising from third-party __array_wrap__ implementations
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class EchoSyncADJ_CASLR_cD(BaseVQEAnsatz):
    """EchoSync-ADJ with CAS Long-Range Tail and Conditional Minimal Dimer (ES-ADJ+CAS-LR+cD).

    This ansatz implements the macro-layer structure:
    UB(φ) -> UJpre(λ_pre; synchronized edges) -> Upair2(η, ζ; two CAS shells)
    -> Ubridge(Θ_P, Λ_P) -> [conditional Udimer] -> UA(θ)
    -> UJpost(λ_post; synchronized edges) -> UJCAS^LR(μ_CAS)

    Notes:
      - The ansatz adapts to the Hamiltonian's spin-orbital count and electrons.
      - Defaults target robust accuracy while keeping zero-parameter identity.
      - All trainable variables come through the `params` vector. Initialization of
        these variables is external to this class.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (PennyLane)
        layers (int, optional): Number of macro-layers L. Default: 3
        jastrow_bins (int, optional): Number of distance bins BJ for Jastrow. Default: 3
        kbridge (int, optional): Number of environment neighbors per CAS orbital. Default: 3
        sigma (Optional[float], optional): Length scale for bridge weights. If None, set adaptively. Default: None
        use_geminal (bool, optional): Include a small geminal pre-rotation U_gem. Default: True
        kref (int, optional): Number of geminal references (HOMO->LUMO style). Default: 1
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        jastrow_bins: int = 3,
        kbridge: int = 3,
        sigma: Optional[float] = None,
        use_geminal: bool = True,
        kref: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        n_mo: int = self.hamiltonian.get_molecular_orbitals()
        n_elec: int = self.hamiltonian.get_electrons()
        n_act_orb: int = self.hamiltonian.get_active_orbitals()

        # Determine actual wire labels from the underlying device (fallback to 0..n_qubits-1)
        dev_wires: Optional[Sequence] = None
        # Try common attribute names used by wrappers to reach the qml.Device
        for attr in ("wires", "qml_device", "device", "qdevice"):
            obj = getattr(self.device, attr, None)
            if obj is None:
                continue
            w = getattr(obj, "wires", None)
            if w is not None:
                dev_wires = list(w)
                break

        # Consistency guards
        if dev_wires is not None:
            available = len(dev_wires)
        else:
            # Fallback to current value if device does not expose wires
            available = self.n_qubits
        # Ensure circuit does not use wires not present on device
        self.n_qubits = min(int(n_spin_orb), int(available))

        if dev_wires is not None and len(dev_wires) >= self.n_qubits:
            self._wire_labels: List = list(dev_wires)[: self.n_qubits]
        else:
            # Fallback: assume contiguous integer-labeled wires
            self._wire_labels = list(range(self.n_qubits))

        self.m_spatial: int = max(1, self.n_qubits // 2)
        self.n_elec: int = n_elec
        self.occ_spatial: int = max(0, min(self.m_spatial, n_elec // 2))

        # Hyperparameters
        self.L: int = max(1, int(layers))
        self.BJ: int = max(1, int(jastrow_bins))
        self.kbridge: int = max(0, int(kbridge))
        self.use_geminal: bool = bool(use_geminal)
        self.kref: int = max(0, int(kref))

        # Choose CAS size
        if n_act_orb and n_act_orb > 0:
            cas_size = int(n_act_orb)
        else:
            # Heuristic: centered window around HOMO-LUMO; 4 ≤ mCAS ≤ ⌊m/2⌋ when possible, but adapt for small systems
            if self.m_spatial <= 2:
                cas_size = self.m_spatial
            else:
                cas_size = min(max(4, self.m_spatial // 2), self.m_spatial)
        cas_size = max(2, min(cas_size, self.m_spatial))  # ensure at least 2 and not exceeding m
        self.m_cas: int = cas_size

        # Center CAS around HOMO
        start_guess = max(0, self.occ_spatial - self.m_cas // 2)
        self.cas_start: int = min(start_guess, max(0, self.m_spatial - self.m_cas))
        self.cas_orbs: List[int] = list(range(self.cas_start, self.cas_start + self.m_cas))

        # Dimer condition (H2-like): CAS has exactly one bonding/antibonding pair
        self.has_dimer: bool = (self.m_cas == 2)

        # Bridge weights per CAS orbital to environment
        env_orbs = [p for p in range(self.m_spatial) if p not in self.cas_orbs]
        if sigma is None:
            sigma_val = max(1.0, float(self.m_cas) / 2.0)
        else:
            sigma_val = float(sigma)
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for p in self.cas_orbs:
            if not env_orbs or self.kbridge == 0:
                self.bridge_neighbors[p] = []
                continue
            # pick closest by index distance
            sorted_env = sorted(env_orbs, key=lambda q: abs(q - p))[: self.kbridge]
            # weights based on index distance only (proxy for overlap/energy gap)
            weights = []
            for q in sorted_env:
                d = abs(q - p)
                w = 1.0 / (d + 1e-3) + 0.3 * qml.numpy.exp(-d / sigma_val)
                weights.append(w)
            wsum = qml.numpy.sum(qml.numpy.array(weights))
            if wsum == 0:
                norm_w = [1.0 / max(1, len(weights))] * len(weights)
            else:
                norm_w = [float(w / wsum) for w in weights]
            self.bridge_neighbors[p] = list(zip(sorted_env, norm_w))

        # Matching pairs for exchanges across the spatial chain
        self.even_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, self.m_spatial - 1, 2)]
        self.odd_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, self.m_spatial - 1, 2)]
        # Union covers all adjacent edges once
        self.chain_pairs: List[Tuple[int, int]] = self.even_pairs + self.odd_pairs

        # CAS shell pairs for Upair2: S1 (gap 1), S2 (gap 2)
        self.cas_pairs_shell1: List[Tuple[int, int]] = [
            (p, q) for p in self.cas_orbs for q in self.cas_orbs if q == p + 1
        ]
        self.cas_pairs_shell2: List[Tuple[int, int]] = [
            (p, q) for p in self.cas_orbs for q in self.cas_orbs if q == p + 2
        ]

        # Jastrow synchronized pair set P_J (per layer identical here): UB/UA + CAS shells
        pj_pairs = set(self.chain_pairs)
        pj_pairs.update(self.cas_pairs_shell1)
        pj_pairs.update(self.cas_pairs_shell2)
        # remove duplicates and keep sorted order by distance then index
        self.pj_pairs: List[Tuple[int, int]] = sorted(list(pj_pairs), key=lambda t: (abs(t[0] - t[1]), t[0], t[1]))

        # CAS long-range pairs (distance >= 3 in spatial index)
        self.cas_lr_pairs: List[Tuple[int, int]] = []
        for i, p in enumerate(self.cas_orbs):
            for q in self.cas_orbs[i + 1 :]:
                if abs(p - q) >= 3:
                    self.cas_lr_pairs.append((p, q))

        # Geminal references (HOMO->LUMO style)
        self.kref_eff: int = 0
        self.homo: Optional[int] = None
        self.lumo: Optional[int] = None
        if self.use_geminal and self.occ_spatial >= 1 and (self.m_spatial - self.occ_spatial) >= 1:
            self.homo = self.occ_spatial - 1
            self.lumo = self.occ_spatial
            self.kref_eff = min(1, int(self.kref))
        else:
            self.kref_eff = 0

        # Parameter count (ordering is fixed and must match circuit parsing)
        m_pairs = max(0, self.m_spatial - 1)  # number of adjacent edges
        n_lambda_pre = self.BJ
        n_lambda_post = self.BJ
        n_mu_cas = 1
        n_bridge = 2 * self.m_cas  # Θ_P and Λ_P for each CAS orbital
        n_gem = 2 * self.kref_eff
        n_layer_scales = 2 * self.L  # s_pre and s_post per layer
        n_per_layer = (
            m_pairs  # UB: φ angles over chain pairs
            + 4  # Upair2: η1, ζ1, η2, ζ2
            + (2 if self.has_dimer else 0)  # χ, υ per layer if dimer
            + m_pairs  # UA: θ angles over chain pairs
        )
        total = n_lambda_pre + n_lambda_post + n_mu_cas + n_bridge + n_gem + n_layer_scales + self.L * n_per_layer

        self.n_params = int(total)

    # ---------------------------- Utility mapping helpers ----------------------------
    def _wires_of_spatial(self, p: int) -> Tuple[int, int]:
        # Interleaved spin mapping: (alpha, beta) wires using device's wire labels
        base = 2 * p
        return self._wire_labels[base], self._wire_labels[base + 1]

    def _apply_orbital_rotation(self, phi: qml.numpy.ndarray, p: int, q: int) -> None:
        pa, pb = self._wires_of_spatial(p)
        qa, qb = self._wires_of_spatial(q)
        qml.OrbitalRotation(phi=phi, wires=[pa, pb, qa, qb])

    def _apply_fswap_spatial(self, phi: qml.numpy.ndarray, p: int, q: int) -> None:
        pa, pb = self._wires_of_spatial(p)
        qa, qb = self._wires_of_spatial(q)
        qml.FermionicSWAP(phi=phi, wires=[pa, qa])
        qml.FermionicSWAP(phi=phi, wires=[pb, qb])

    def _apply_pair_lock(self, zeta: qml.numpy.ndarray, p: int) -> None:
        # e^{i zeta n_{pα} n_{pβ}} = RZ_pα(zeta/2) RZ_pβ(zeta/2) * IsingZZ_{αβ}(-zeta/2)
        pa, pb = self._wires_of_spatial(p)
        half = zeta / 2.0
        qml.RZ(phi=half, wires=pa)
        qml.RZ(phi=half, wires=pb)
        qml.IsingZZ(phi=-half, wires=[pa, pb])

    def _apply_jastrow_spatial(self, lam: qml.numpy.ndarray, p: int, q: int) -> None:
        # e^{i lam n_P n_Q} with n_P = n_{Pα}+n_{Pβ}. Implement sum over spins.
        for sa in self._wires_of_spatial(p):
            for sb in self._wires_of_spatial(q):
                half = lam / 2.0
                qml.RZ(phi=half, wires=sa)
                qml.RZ(phi=half, wires=sb)
                qml.IsingZZ(phi=-half, wires=[sa, sb])

    def _bin_index(self, d: int) -> int:
        # Distance bin in [0, BJ-1]
        b = max(1, min(self.BJ, d))
        return b - 1

    # ---------------------------------------------------------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ES-ADJ+CAS-LR+cD ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        n_qubits = self.n_qubits
        # 1) Prepare RHF reference |Phi_RHF>
        occ = self.n_elec
        occ = max(0, min(n_qubits, occ))
        hf = qml.numpy.zeros(n_qubits, dtype=int)
        if occ > 0:
            hf[:occ] = 1
        qml.BasisState(state=hf, wires=self._wire_labels)

        # Parameter parsing (ordering must match __init__ determination)
        idx = 0
        # Global Jastrow bins
        lambda_pre = [params[idx + i] for i in range(self.BJ)]
        idx += self.BJ
        lambda_post = [params[idx + i] for i in range(self.BJ)]
        idx += self.BJ
        # CAS long-range scalar
        mu_cas = params[idx]
        idx += 1
        # Bridge parameters per CAS orbital: Θ_P then Λ_P
        theta_bridge: Dict[int, qml.numpy.ndarray] = {}
        lambda_bridge: Dict[int, qml.numpy.ndarray] = {}
        for p in self.cas_orbs:
            theta_bridge[p] = params[idx]
            idx += 1
        for p in self.cas_orbs:
            lambda_bridge[p] = params[idx]
            idx += 1
        # Geminal references
        gammas: List[qml.numpy.ndarray] = []
        deltas: List[qml.numpy.ndarray] = []
        for _ in range(self.kref_eff):
            gammas.append(params[idx])
            idx += 1
            deltas.append(params[idx])
            idx += 1
        # Layer scalers
        s_pre = [params[idx + i] for i in range(self.L)]
        idx += self.L
        s_post = [params[idx + i] for i in range(self.L)]
        idx += self.L

        # 2) Geminal pre-rotation U_gem (HOMO->LUMO)
        if self.kref_eff == 1 and self.homo is not None and self.lumo is not None:
            # Double excitation (pair transfer) and pair-locks
            homo_a, homo_b = self._wires_of_spatial(self.homo)
            lumo_a, lumo_b = self._wires_of_spatial(self.lumo)
            qml.DoubleExcitation(phi=gammas[0], wires=[homo_a, homo_b, lumo_a, lumo_b])
            # pair lock both orbitals with delta
            self._apply_pair_lock(deltas[0], self.homo)
            self._apply_pair_lock(deltas[0], self.lumo)

        # Precompute per-layer counts for exchange
        m_pairs = len(self.chain_pairs)

        # 3) Macro-layers
        for ell in range(self.L):
            # UB(φ): parameterized fSWAP on chain pairs (even, then odd)
            for j in range(m_pairs):
                phi = params[idx]
                idx += 1
                p, q = self.chain_pairs[j]
                self._apply_fswap_spatial(phi, p, q)

            # UJpre: Jastrow on synchronized set P_J with layer scaling
            scale_pre = s_pre[ell]
            for (p, q) in self.pj_pairs:
                d = abs(p - q)
                b = self._bin_index(d)
                lam_eff = scale_pre * lambda_pre[b]
                self._apply_jastrow_spatial(lam_eff, p, q)

            # Upair2: CAS shells
            # η1, ζ1, η2, ζ2 (per layer)
            eta1 = params[idx]
            idx += 1
            zeta1 = params[idx]
            idx += 1
            eta2 = params[idx]
            idx += 1
            zeta2 = params[idx]
            idx += 1
            for (p, q) in self.cas_pairs_shell1:
                self._apply_orbital_rotation(eta1, p, q)
                self._apply_pair_lock(zeta1, p)
                self._apply_pair_lock(zeta1, q)
            for (p, q) in self.cas_pairs_shell2:
                self._apply_orbital_rotation(eta2, p, q)
                self._apply_pair_lock(zeta2, p)
                self._apply_pair_lock(zeta2, q)

            # Ubridge: for each CAS orbital P, connect to top kbridge env neighbors
            for p in self.cas_orbs:
                if p not in self.bridge_neighbors:
                    continue
                for (q, w) in self.bridge_neighbors[p]:
                    # XY bridges
                    self._apply_orbital_rotation(theta_bridge[p] * w, p, q)
                    # ZZ (density) bridges
                    self._apply_jastrow_spatial(lambda_bridge[p] * w, p, q)

            # Conditional minimal dimer (only if CAS has exactly two orbitals)
            if self.has_dimer:
                chi = params[idx]
                idx += 1
                nu = params[idx]
                idx += 1
                a, b = self.cas_orbs[0], self.cas_orbs[1]
                self._apply_orbital_rotation(chi, a, b)
                self._apply_pair_lock(nu, a)
                self._apply_pair_lock(nu, b)

            # UA(θ): spin-restricted XY (Givens) on chain pairs (even, then odd)
            for j in range(m_pairs):
                theta = params[idx]
                idx += 1
                p, q = self.chain_pairs[j]
                self._apply_orbital_rotation(theta, p, q)

            # UJpost: with layer scaling
            scale_post = s_post[ell]
            for (p, q) in self.pj_pairs:
                d = abs(p - q)
                b = self._bin_index(d)
                lam_eff = scale_post * lambda_post[b]
                self._apply_jastrow_spatial(lam_eff, p, q)

            # UJCAS^LR(μ_CAS): within CAS, pairs with distance ≥ 3
            if self.cas_lr_pairs:
                for (p, q) in self.cas_lr_pairs:
                    self._apply_jastrow_spatial(mu_cas, p, q)

        # Ensure we consumed all parameters
        # (no measurement or return; evaluation is handled by external VQE driver)
        _ = idx  # for readability; no-op
