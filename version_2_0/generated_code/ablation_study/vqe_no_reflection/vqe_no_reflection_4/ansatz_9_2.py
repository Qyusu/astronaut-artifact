from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ERcD3SCSMAnsatz(BaseVQEAnsatz):
    """EchoRevert with Conditional Minimal Dimer, Third Shell (mCAS≥6), and Cross‑Shell Mixer (ER‑cD‑3S‑CSM).

    Macro-layer (per layer ℓ):
        UB(φℓ) → UJ(λ) → Upair2(ηℓ, ζℓ) → Ubridge({ΘP,ΛP}) → Udimer^(ℓ) [conditional] → Ucross(κℓ) → UA(θℓ) → UJ(λ)
    Prepend geminal seed Ugem and RHF reference state preparation.

    The ansatz is spin-restricted and number-conserving, independent of qubit count.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of macro-layers. Default 3.
        BJ (int, optional): number of Jastrow distance bins. Default 3.
        kbridge (int, optional): number of environment neighbors per CAS orbital. Default 3.
        Kref (int, optional): geminal occupied–virtual spatial pairs. Default 2.
        sigma_bridge (float, optional): decay scale for bridge weights versus chain distance. Default 1.5.
        enable_shell3 (Optional[bool], optional): force-enable/disable third shell. If None, auto (mCAS ≥ 6). Default None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        kbridge: int = 3,
        Kref: int = 2,
        sigma_bridge: float = 1.5,
        enable_shell3: Optional[bool] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        self.m_spatial: int = max(1, n_spin_orb // 2)
        self.nelec: int = self.hamiltonian.get_electrons()
        self.nocc_spatial: int = max(0, self.nelec // 2)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.BJ: int = max(1, int(BJ))
        self.kbridge: int = max(0, int(kbridge))
        self.Kref: int = max(0, int(Kref))
        self.sigma_bridge: float = float(sigma_bridge)

        # CAS selection heuristic: prefer active space if available; otherwise center window near HOMO-LUMO
        m_active = int(self.hamiltonian.get_active_orbitals())
        m_half = max(1, self.m_spatial // 2)
        target_cas = m_active if m_active >= 4 else m_half
        if self.m_spatial < 4:
            self.mCAS: int = self.m_spatial
        else:
            self.mCAS = min(self.m_spatial, max(4, target_cas))
        # Contiguous CAS window centered near HOMO-LUMO
        cas_start = 0
        if self.m_spatial > self.mCAS:
            cas_start = max(0, min(self.m_spatial - self.mCAS, self.nocc_spatial - self.mCAS // 2))
        self.cas_orbs: List[int] = list(range(cas_start, cas_start + self.mCAS))

        # Third shell auto-toggle
        if enable_shell3 is None:
            self.use_shell3: bool = self.mCAS >= 6
        else:
            self.use_shell3 = bool(enable_shell3)

        # Conditional minimal dimer activation (H2-like)
        # Heuristic: minimal basis (≤2 spatial), single occupied spatial orbital, CAS small (≤2)
        self.dimer_active: bool = self.m_spatial <= 2 and self.nocc_spatial == 1 and len(self.cas_orbs) <= 2
        # Dimer pair indices (bonding HOMO -> antibonding LUMO)
        self._dimer_pair: Optional[Tuple[int, int]] = None
        if self.dimer_active:
            b = max(0, self.nocc_spatial - 1)
            a = min(self.m_spatial - 1, self.nocc_spatial)
            if b != a and 0 <= b < self.m_spatial and 0 <= a < self.m_spatial:
                self._dimer_pair = (b, a)
            else:
                self.dimer_active = False

        # Chain matchings for exchange layers on full spatial chain
        self.even_bonds: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.m_spatial - 1, 2)]
        self.odd_bonds: List[Tuple[int, int]] = [(p, p + 1) for p in range(1, self.m_spatial - 1, 2)]

        # Jastrow binning by chain distance (BJ=3 default: 1,2,>=3)
        def bin_of_distance(d: int) -> int:
            if self.BJ == 1:
                return 0
            if self.BJ == 2:
                return 0 if d <= 1 else 1
            if d <= 1:
                return 0
            if d == 2:
                return 1
            return 2

        # Precompute Jastrow wire pairs per bin (spin-restricted: α-α and β-β)
        self.jastrow_pairs: List[Tuple[int, int, int]] = []  # (wire_i, wire_j, bin)
        for p in range(self.m_spatial):
            for q in range(p + 1, self.m_spatial):
                d = abs(p - q)
                b = bin_of_distance(d)
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                if qa < self.n_qubits:
                    self.jastrow_pairs.append((pa, qa, b))
                if qb < self.n_qubits:
                    self.jastrow_pairs.append((pb, qb, b))

        # Bridge neighbors and normalized weights per CAS orbital (based on chain distance only)
        env_orbs = [o for o in range(self.m_spatial) if o not in self.cas_orbs]
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_orbs:
            if self.kbridge <= 0 or len(env_orbs) == 0:
                self.bridge_neighbors[P] = []
                continue
            candidates = sorted(env_orbs, key=lambda q: (abs(q - P), q))
            chosen = candidates[: min(self.kbridge, len(candidates))]
            # weights ∝ exp(-|Δ|/σ)
            raw = [qml.numpy.exp(-abs(q - P) / self.sigma_bridge) for q in chosen]
            s = float(sum(raw)) if len(raw) > 0 else 1.0
            weights = [float(w / s) for w in raw] if s > 0 else [1.0 / len(chosen)] * max(1, len(chosen))
            self.bridge_neighbors[P] = list(zip(chosen, weights))

        # Shell matchings inside CAS (disjoint per shell via parity alternation)
        def shell_pairs_in_layer(delta: int, layer: int) -> List[Tuple[int, int]]:
            pairs: List[Tuple[int, int]] = []
            if self.mCAS < delta + 1:
                return pairs
            start = (layer + delta) % 2
            cas_min, cas_max = self.cas_orbs[0], self.cas_orbs[-1]
            for p in range(cas_min + start, cas_max - delta + 1, 2):
                q = p + delta
                if p in self.cas_orbs and q in self.cas_orbs:
                    pairs.append((p, q))
            return pairs

        self.shell_pairs_per_layer: Dict[int, Dict[int, List[Tuple[int, int]]]] = {}
        for ell in range(self.L):
            self.shell_pairs_per_layer[ell] = {
                1: shell_pairs_in_layer(1, ell),
                2: shell_pairs_in_layer(2, ell),
                3: shell_pairs_in_layer(3, ell) if self.use_shell3 else [],
            }

        # Cross-shell: sparse |Δ|=2 matching with opposite parity to shell-2 in same layer
        self.cross_pairs_per_layer: Dict[int, List[Tuple[int, int]]] = {}
        for ell in range(self.L):
            self.cross_pairs_per_layer[ell] = shell_pairs_in_layer(2, ell + 1)

        # -----------------------------
        # Parameter index allocation
        # -----------------------------
        self._idx_gem: List[Tuple[int, int, int, int]] = []  # (gamma_idx, delta_idx, ok, vk)
        self._idx_jastrow: List[int] = []  # lambda per bin (shared across layers)
        self._idx_bridge: Dict[int, Tuple[int, int]] = {}  # P -> (Theta_idx, Lambda_idx)
        self._idx_UB: Dict[int, List[int]] = {}  # layer -> indices for even then odd bonds
        self._idx_UA: Dict[int, List[int]] = {}  # layer -> indices for even then odd bonds
        self._idx_pair_eta: Dict[int, Dict[int, int]] = {}  # layer -> {shell: eta_idx}
        self._idx_pair_zeta: Dict[int, Dict[int, int]] = {}  # layer -> {shell: zeta_idx}
        self._idx_cross: Dict[int, int] = {}  # layer -> kappa_idx
        self._idx_dimer: Dict[int, Tuple[int, int]] = {}  # layer -> (chi_idx, upsilon_idx)

        next_idx = 0

        # Geminal seed: choose frontier occupied-virtual pairs
        occ_max = min(self.nocc_spatial, self.m_spatial)
        vir_min = min(self.m_spatial, self.nocc_spatial)
        ok_list = [occ_max - 1 - k for k in range(self.Kref) if occ_max - 1 - k >= 0]
        vk_list = [vir_min + k for k in range(self.Kref) if vir_min + k < self.m_spatial]
        n_pairs = min(len(ok_list), len(vk_list))
        for k in range(n_pairs):
            g_idx = next_idx
            d_idx = next_idx + 1
            self._idx_gem.append((g_idx, d_idx, ok_list[k], vk_list[k]))
            next_idx += 2

        # Jastrow lambdas
        for _ in range(self.BJ):
            self._idx_jastrow.append(next_idx)
            next_idx += 1

        # Bridge parameters per CAS orbital
        for P in self.cas_orbs:
            th_idx = next_idx
            la_idx = next_idx + 1
            self._idx_bridge[P] = (th_idx, la_idx)
            next_idx += 2

        # Per-layer sections
        for ell in range(self.L):
            # UB exchange parameters (one per bond)
            ub_indices: List[int] = []
            for _ in self.even_bonds:
                ub_indices.append(next_idx)
                next_idx += 1
            for _ in self.odd_bonds:
                ub_indices.append(next_idx)
                next_idx += 1
            self._idx_UB[ell] = ub_indices

            # Upair2 shell parameters (shared per shell in this layer)
            self._idx_pair_eta[ell] = {}
            self._idx_pair_zeta[ell] = {}
            for shell in (1, 2, 3):
                if shell == 3 and not self.use_shell3:
                    continue
                if len(self.shell_pairs_per_layer[ell][shell]) == 0:
                    continue
                self._idx_pair_eta[ell][shell] = next_idx
                self._idx_pair_zeta[ell][shell] = next_idx + 1
                next_idx += 2

            # Dimer parameters if active
            if self.dimer_active and self._dimer_pair is not None:
                chi_idx = next_idx
                ups_idx = next_idx + 1
                self._idx_dimer[ell] = (chi_idx, ups_idx)
                next_idx += 2

            # Ucross parameter
            self._idx_cross[ell] = next_idx
            next_idx += 1

            # UA exchange parameters
            ua_indices: List[int] = []
            for _ in self.even_bonds:
                ua_indices.append(next_idx)
                next_idx += 1
            for _ in self.odd_bonds:
                ua_indices.append(next_idx)
                next_idx += 1
            self._idx_UA[ell] = ua_indices

        # Total number of parameters
        self.n_params = next_idx

    # --------------------------
    # Helper mapping and gates
    # --------------------------
    def _wires_alpha(self, p: int) -> int:
        return 2 * p

    def _wires_beta(self, p: int) -> int:
        return 2 * p + 1

    def _apply_spin_restricted_XY(self, phi: float, p: int, q: int) -> None:
        pa, qa = self._wires_alpha(p), self._wires_alpha(q)
        pb, qb = self._wires_beta(p), self._wires_beta(q)
        if qa < self.n_qubits:
            qml.IsingXX(phi=phi, wires=[pa, qa])
            qml.IsingYY(phi=phi, wires=[pa, qa])
        if qb < self.n_qubits:
            qml.IsingXX(phi=phi, wires=[pb, qb])
            qml.IsingYY(phi=phi, wires=[pb, qb])

    def _apply_onsite_ZZ_pair(self, phi: float, p: int) -> None:
        pa, pb = self._wires_alpha(p), self._wires_beta(p)
        if pb < self.n_qubits:
            qml.IsingZZ(phi=phi, wires=[pa, pb])

    def _apply_density_ZZ(self, phi: float, p: int, q: int) -> None:
        pa, qa = self._wires_alpha(p), self._wires_alpha(q)
        pb, qb = self._wires_beta(p), self._wires_beta(q)
        if qa < self.n_qubits:
            qml.IsingZZ(phi=phi, wires=[pa, qa])
        if qb < self.n_qubits:
            qml.IsingZZ(phi=phi, wires=[pb, qb])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ER-cD-3S-CSM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note: Do not reassign or modify 'params' itself.
        """
        # Prepare RHF reference |Phi_RHF>
        occ_bits = [1 if i < 2 * self.nocc_spatial else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

        # Geminal seed Ugem
        for g_idx, d_idx, ok, vk in self._idx_gem:
            gamma = params[g_idx]
            delta = params[d_idx]
            self._apply_spin_restricted_XY(phi=gamma, p=ok, q=vk)
            self._apply_onsite_ZZ_pair(phi=delta, p=ok)
            self._apply_onsite_ZZ_pair(phi=delta, p=vk)

        # Shared Jastrow lambdas
        j_lams = [params[idx] for idx in self._idx_jastrow]

        # Macro-layers
        for ell in range(self.L):
            # UB exchange (two disjoint matchings on chain)
            ub_list = self._idx_UB[ell]
            k = 0
            for (p, q) in self.even_bonds:
                self._apply_spin_restricted_XY(phi=params[ub_list[k]], p=p, q=q)
                k += 1
            for (p, q) in self.odd_bonds:
                self._apply_spin_restricted_XY(phi=params[ub_list[k]], p=p, q=q)
                k += 1

            # UJ: spin-summed density-density by distance bins
            for wi, wj, b in self.jastrow_pairs:
                lam = j_lams[min(b, len(j_lams) - 1)]
                qml.IsingZZ(phi=lam, wires=[wi, wj])

            # Upair2 across CAS shells (shared per shell per layer)
            eta_map = self._idx_pair_eta.get(ell, {})
            zeta_map = self._idx_pair_zeta.get(ell, {})
            for shell in (1, 2, 3):
                if shell == 3 and not self.use_shell3:
                    continue
                pairs = self.shell_pairs_per_layer[ell][shell]
                if len(pairs) == 0:
                    continue
                eta = params[eta_map[shell]] if shell in eta_map else 0.0
                zeta = params[zeta_map[shell]] if shell in zeta_map else 0.0
                for (P, Q) in pairs:
                    self._apply_spin_restricted_XY(phi=eta, p=P, q=Q)
                    self._apply_onsite_ZZ_pair(phi=zeta, p=P)
                    self._apply_onsite_ZZ_pair(phi=zeta, p=Q)

            # Ubridge: CAS to environment with normalized weights
            for P in self.cas_orbs:
                th_idx, la_idx = self._idx_bridge[P]
                thetaP = params[th_idx]
                lambdaP = params[la_idx]
                for (Q, w) in self.bridge_neighbors[P]:
                    if w == 0.0:
                        continue
                    self._apply_spin_restricted_XY(phi=thetaP * w, p=P, q=Q)
                    self._apply_density_ZZ(phi=lambdaP * w, p=P, q=Q)

            # Udimer (conditional) placed immediately before cross/UA according to spec ordering
            if self.dimer_active and self._dimer_pair is not None:
                chi_idx, ups_idx = self._idx_dimer[ell]
                b, a = self._dimer_pair
                self._apply_spin_restricted_XY(phi=params[chi_idx], p=b, q=a)
                self._apply_onsite_ZZ_pair(phi=params[ups_idx], p=b)
                self._apply_onsite_ZZ_pair(phi=params[ups_idx], p=a)

            # Ucross: cross-shell mixer (single matching per layer)
            kappa = params[self._idx_cross[ell]]
            for (P, Q) in self.cross_pairs_per_layer[ell]:
                self._apply_spin_restricted_XY(phi=kappa, p=P, q=Q)

            # UA exchange (two disjoint matchings)
            ua_list = self._idx_UA[ell]
            k = 0
            for (p, q) in self.even_bonds:
                self._apply_spin_restricted_XY(phi=params[ua_list[k]], p=p, q=q)
                k += 1
            for (p, q) in self.odd_bonds:
                self._apply_spin_restricted_XY(phi=params[ua_list[k]], p=p, q=q)
                k += 1

            # UJ again
            for wi, wj, b in self.jastrow_pairs:
                lam = j_lams[min(b, len(j_lams) - 1)]
                qml.IsingZZ(phi=lam, wires=[wi, wj])
