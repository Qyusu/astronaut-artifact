from typing import cast, Dict, List, Optional, Sequence, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class EchoSyncADJ_dwCASLR(BaseVQEAnsatz):
    """EchoSync-ADJ with Distance-Weighted CAS Tail (No Dimers) (ES-ADJ+dwCAS-LR).

    Macro-layer per ell:
      UB(φ) -> UJpre(λpre; synchronized pairs) -> Upair2(η, ζ; two CAS shells)
      -> Ubridge(Θ_P, Λ_P) -> UA(θ) -> UJpost(λpost; synchronized pairs) -> UJCAS^LR(μCAS, K)
    preceded by a compact geminal seed U_gem. No dimers are used.

    Defaults are chosen for robust accuracy and device-agnostic behavior.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of macro-layers L (default: 3)
        jastrow_bins (int, optional): number of distance bins BJ for Jastrow (default: 3)
        kbridge (int, optional): top-k environment neighbors per CAS orbital (default: 3)
        sigma (Optional[float], optional): distance length scale for bridge weights; if None, set adaptively (default: None)
        use_geminal (bool, optional): include compact geminal pre-rotation (default: True)
        kref (int, optional): number of geminal references (HOMO->LUMO style). Effective max 1 here (default: 1)
        eps_cas_lr (float, optional): epsilon in K(P,Q)=1/(d+eps)^2 for CAS-LR (default: 1.0e-2)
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
        eps_cas_lr: float = 1.0e-2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = int(self.hamiltonian.get_spin_orbitals())
        n_mo: int = self.hamiltonian.get_molecular_orbitals()
        n_elec: int = self.hamiltonian.get_electrons()
        n_act_orb: int = self.hamiltonian.get_active_orbitals()

        # Do not exceed the Hamiltonian/device-defined number of wires
        if n_spin_orb > 0:
            self.n_qubits = int(min(self.n_qubits, n_spin_orb))
        # Additionally clamp to device wires if available
        try:
            dev_num_wires = None
            if hasattr(device, "num_wires"):
                dev_num_wires = int(getattr(device, "num_wires"))
            elif hasattr(device, "wires"):
                dev_num_wires = len(getattr(device, "wires"))
            elif hasattr(device, "device"):
                _d = getattr(device, "device")
                if hasattr(_d, "num_wires"):
                    dev_num_wires = int(getattr(_d, "num_wires"))
                elif hasattr(_d, "wires"):
                    dev_num_wires = len(getattr(_d, "wires"))
            if dev_num_wires is not None:
                self.n_qubits = min(self.n_qubits, dev_num_wires)
        except Exception:
            pass

        self.m_spatial: int = max(1, self.n_qubits // 2)
        self.n_elec: int = n_elec
        self.occ_spatial: int = max(0, min(self.m_spatial, n_elec // 2))

        # Hyperparameters
        self.L: int = max(1, int(layers))
        self.BJ: int = max(1, int(jastrow_bins))
        self.kbridge: int = max(0, int(kbridge))
        self.use_geminal: bool = bool(use_geminal)
        self.kref: int = max(0, int(kref))
        self.eps_cas_lr: float = float(eps_cas_lr)

        # Choose CAS size/window
        if n_act_orb and n_act_orb > 0:
            cas_size = int(n_act_orb)
        else:
            if self.m_spatial <= 2:
                cas_size = self.m_spatial
            else:
                cas_size = min(max(4, self.m_spatial // 2), self.m_spatial)
        cas_size = max(2, min(cas_size, self.m_spatial))
        self.m_cas: int = cas_size

        # Center CAS around HOMO
        start_guess = max(0, self.occ_spatial - self.m_cas // 2)
        self.cas_start: int = min(start_guess, max(0, self.m_spatial - self.m_cas))
        self.cas_orbs: List[int] = list(range(self.cas_start, self.cas_start + self.m_cas))

        # Bridge neighbors and weights per CAS orbital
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
            sorted_env = sorted(env_orbs, key=lambda q: abs(q - p))[: self.kbridge]
            weights = []
            for q in sorted_env:
                d = abs(q - p)
                w = 1.0 / (d + 1.0e-3) + 0.3 * np.exp(-d / sigma_val)
                weights.append(w)
            wsum = float(np.sum(np.array(weights, dtype=float))) if weights else 1.0
            if wsum == 0.0:
                norm_w = [1.0 / max(1, len(weights))] * len(weights)
            else:
                norm_w = [float(w / wsum) for w in weights]
            self.bridge_neighbors[p] = list(zip(sorted_env, norm_w))

        # Chain matchings for exchanges (adjacent spatial pairs)
        self.even_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, self.m_spatial - 1, 2)]
        self.odd_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, self.m_spatial - 1, 2)]
        self.chain_pairs: List[Tuple[int, int]] = self.even_pairs + self.odd_pairs

        # CAS shell pairs for Upair2: nearest (S1) and next-nearest (S2)
        self.cas_pairs_shell1: List[Tuple[int, int]] = [
            (p, q) for p in self.cas_orbs for q in self.cas_orbs if q == p + 1
        ]
        self.cas_pairs_shell2: List[Tuple[int, int]] = [
            (p, q) for p in self.cas_orbs for q in self.cas_orbs if q == p + 2
        ]

        # Layer-synchronized Jastrow pairs P_J: UB/UA pairs union CAS shells
        pj_pairs = set(self.chain_pairs)
        pj_pairs.update(self.cas_pairs_shell1)
        pj_pairs.update(self.cas_pairs_shell2)
        self.pj_pairs: List[Tuple[int, int]] = sorted(list(pj_pairs), key=lambda t: (abs(t[0] - t[1]), t[0], t[1]))

        # CAS long-range pairs with distance weighting (d >= 3)
        self.cas_lr_pairs: List[Tuple[int, int]] = []
        self.cas_lr_kernel: Dict[Tuple[int, int], float] = {}
        for i, p in enumerate(self.cas_orbs):
            for q in self.cas_orbs[i + 1 :]:
                d = abs(p - q)
                if d >= 3:
                    self.cas_lr_pairs.append((p, q))
                    self.cas_lr_kernel[(p, q)] = 1.0 / ((d + self.eps_cas_lr) ** 2)

        # Geminal seed (HOMO->LUMO)
        self.kref_eff: int = 0
        self.homo: Optional[int] = None
        self.lumo: Optional[int] = None
        if self.use_geminal and self.occ_spatial >= 1 and (self.m_spatial - self.occ_spatial) >= 1:
            self.homo = self.occ_spatial - 1
            self.lumo = self.occ_spatial
            self.kref_eff = min(1, int(self.kref))
        else:
            self.kref_eff = 0

        # Parameter count (fixed parsing order)
        m_pairs = max(0, self.m_spatial - 1)
        n_lambda_pre = self.BJ
        n_lambda_post = self.BJ
        n_mu_cas = 1
        n_bridge = 2 * self.m_cas  # Θ_P and Λ_P per CAS orbital
        n_gem = 2 * self.kref_eff   # gamma and delta
        n_layer_scales = 2 * self.L  # s_pre and s_post per layer
        n_per_layer = (
            m_pairs  # UB: φ on adjacent pairs
            + 4      # Upair2: η1, ζ1, η2, ζ2
            + m_pairs  # UA: θ on adjacent pairs
        )
        total = n_lambda_pre + n_lambda_post + n_mu_cas + n_bridge + n_gem + n_layer_scales + self.L * n_per_layer
        self.n_params = int(total)

    # ---------------------------- mapping helpers ----------------------------
    def _wires_of_spatial(self, p: int) -> Tuple[int, int]:
        return 2 * p, 2 * p + 1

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
        pa, pb = self._wires_of_spatial(p)
        half = zeta / 2.0
        qml.RZ(phi=half, wires=pa)
        qml.RZ(phi=half, wires=pb)
        qml.IsingZZ(phi=-half, wires=[pa, pb])

    def _apply_jastrow_spatial(self, lam: qml.numpy.ndarray, p: int, q: int) -> None:
        for sa in self._wires_of_spatial(p):
            for sb in self._wires_of_spatial(q):
                half = lam / 2.0
                qml.RZ(phi=half, wires=sa)
                qml.RZ(phi=half, wires=sb)
                qml.IsingZZ(phi=-half, wires=[sa, sb])

    def _bin_index(self, d: int) -> int:
        b = max(1, min(self.BJ, d))
        return b - 1

    # ------------------------------------------------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ES-ADJ+dwCAS-LR ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        n_qubits = self.n_qubits

        # RHF reference |Phi_RHF>
        occ = max(0, min(n_qubits, self.n_elec))
        hf = qml.numpy.zeros(n_qubits, dtype=int)
        if occ > 0:
            hf[:occ] = 1
        qml.BasisState(state=hf, wires=list(range(n_qubits)))

        # Parse parameters (must match __init__ count/order)
        idx = 0
        # Global Jastrow bins
        lambda_pre = [params[idx + i] for i in range(self.BJ)]
        idx += self.BJ
        lambda_post = [params[idx + i] for i in range(self.BJ)]
        idx += self.BJ
        # CAS long-range scalar
        mu_cas = params[idx]
        idx += 1
        # Bridge parameters per CAS orbital: first Θ_P then Λ_P (both length m_cas)
        theta_bridge: Dict[int, qml.numpy.ndarray] = {}
        lambda_bridge: Dict[int, qml.numpy.ndarray] = {}
        for p in self.cas_orbs:
            theta_bridge[p] = params[idx]
            idx += 1
        for p in self.cas_orbs:
            lambda_bridge[p] = params[idx]
            idx += 1
        # Geminal references (HOMO->LUMO)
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

        # Geminal seed U_gem
        if self.kref_eff == 1 and self.homo is not None and self.lumo is not None:
            h_a, h_b = self._wires_of_spatial(self.homo)
            l_a, l_b = self._wires_of_spatial(self.lumo)
            qml.DoubleExcitation(phi=gammas[0], wires=[h_a, h_b, l_a, l_b])
            self._apply_pair_lock(deltas[0], self.homo)
            self._apply_pair_lock(deltas[0], self.lumo)

        m_pairs = len(self.chain_pairs)

        # Macro-layers
        for ell in range(self.L):
            # UB(φ): identity-preserving fermionic exchange on adjacent spatial pairs
            for j in range(m_pairs):
                phi = params[idx]
                idx += 1
                p, q = self.chain_pairs[j]
                self._apply_fswap_spatial(phi, p, q)

            # UJpre: synchronized Jastrow over P_J with layer scaling
            scale_pre = s_pre[ell]
            for (p, q) in self.pj_pairs:
                d = abs(p - q)
                b = self._bin_index(d)
                lam_eff = scale_pre * lambda_pre[b]
                self._apply_jastrow_spatial(lam_eff, p, q)

            # Upair2: two CAS shells with pair locks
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

            # Ubridge: per-CAS orbital bridges to top-k environment neighbors
            for p in self.cas_orbs:
                for (q, w) in self.bridge_neighbors.get(p, []):
                    self._apply_orbital_rotation(theta_bridge[p] * w, p, q)
                    self._apply_jastrow_spatial(lambda_bridge[p] * w, p, q)

            # UA(θ): spin-restricted XY on adjacent spatial pairs
            for j in range(m_pairs):
                theta = params[idx]
                idx += 1
                p, q = self.chain_pairs[j]
                self._apply_orbital_rotation(theta, p, q)

            # UJpost: synchronized Jastrow with layer scaling
            scale_post = s_post[ell]
            for (p, q) in self.pj_pairs:
                d = abs(p - q)
                b = self._bin_index(d)
                lam_eff = scale_post * lambda_post[b]
                self._apply_jastrow_spatial(lam_eff, p, q)

            # UJCAS^LR(μCAS, K): CAS-only long-range density tail with distance kernel
            if self.cas_lr_pairs:
                for (p, q) in self.cas_lr_pairs:
                    k_pq = self.cas_lr_kernel[(p, q)]
                    self._apply_jastrow_spatial(mu_cas * k_pq, p, q)

        _ = idx  # consumed parameter index (no measurement here)
