from typing import cast, List, Tuple, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import math


class ER3SCSMAnsatz(BaseVQEAnsatz):
    """EchoRevert with Third CAS Shell and Cross‑Shell Mixer (ER‑3S‑CSM).

    This ansatz follows the macro-layer structure:
        UB -> UJ -> Upair2 -> Ubridge -> Ucross -> UA -> UJ,
    preceded by a geminal seed Ugem, and prepares the RHF reference state.

    Hyperparameters have robust defaults designed for accuracy across systems without
    system-specific integrals. The structure adapts automatically to the number of qubits.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of macro-layers. Defaults to 3.
        BJ (int, optional): number of Jastrow distance bins. Defaults to 3.
        kbridge (int, optional): number of environment neighbors per CAS orbital for bridges. Defaults to 3.
        Kref (int, optional): number of occupied-virtual spatial pairs in geminal seed. Defaults to 2.
        sigma_bridge (float, optional): decay scale for bridge weights with chain distance. Defaults to 1.5.
        enable_shell3 (bool | None, optional): force-enable/disable shell-3. If None, auto-enable when mCAS >= 6.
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
        enable_shell3: bool | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic counts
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

        # Active/CAS selection heuristics
        m_active = max(0, int(self.hamiltonian.get_active_orbitals()))
        m_half = max(1, self.m_spatial // 2)
        target_cas = m_active if m_active >= 4 else m_half
        self.mCAS: int = min(self.m_spatial, max(4, target_cas)) if self.m_spatial >= 4 else self.m_spatial
        # Choose a contiguous CAS window centered near HOMO-LUMO
        cas_start = 0
        if self.m_spatial > self.mCAS:
            cas_start = max(0, min(self.m_spatial - self.mCAS, self.nocc_spatial - self.mCAS // 2))
        self.cas_orbs: List[int] = list(range(cas_start, cas_start + self.mCAS))

        # Shell-3 toggle
        if enable_shell3 is None:
            self.use_shell3: bool = self.mCAS >= 6
        else:
            self.use_shell3 = bool(enable_shell3)

        # Precompute chain pairings
        self.even_bonds: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.m_spatial - 1, 2)]
        self.odd_bonds: List[Tuple[int, int]] = [(p, p + 1) for p in range(1, self.m_spatial - 1, 2)]

        # Jastrow binning by chain distance
        def bin_of_distance(d: int) -> int:
            if self.BJ == 1:
                return 0
            if self.BJ == 2:
                return 0 if d <= 1 else 1
            # BJ >= 3 default: nearest, next-nearest, rest
            if d <= 1:
                return 0
            if d == 2:
                return 1
            return 2

        # Build Jastrow target wire pairs per bin (spin-restricted: alpha-alpha and beta-beta)
        self.jastrow_pairs: List[Tuple[int, int, int]] = []  # (wire_i, wire_j, bin)
        for p in range(self.m_spatial):
            for q in range(p + 1, self.m_spatial):
                d = abs(p - q)
                b = bin_of_distance(d)
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                # alpha-alpha pair if both wires exist on device
                if pa < self.n_qubits and qa < self.n_qubits:
                    self.jastrow_pairs.append((pa, qa, b))
                # beta-beta pair if both wires exist on device
                if pb < self.n_qubits and qb < self.n_qubits:
                    self.jastrow_pairs.append((pb, qb, b))

        # Precompute bridge neighbors and weights per CAS orbital
        env_orbs = [o for o in range(self.m_spatial) if o not in self.cas_orbs]
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_orbs:
            if self.kbridge <= 0 or len(env_orbs) == 0:
                self.bridge_neighbors[P] = []
                continue
            # sort environment by chain distance, then index for determinism
            candidates = sorted(env_orbs, key=lambda q: (abs(q - P), q))
            chosen = candidates[: min(self.kbridge, len(candidates))]
            # weights ~ exp(-distance / sigma)
            raw_w = [math.exp(-abs(q - P) / self.sigma_bridge) for q in chosen]
            s = float(sum(raw_w)) if len(raw_w) > 0 else 1.0
            weights = [float(w / s) for w in raw_w] if s > 0 else [1.0 / len(chosen)] * len(chosen)
            self.bridge_neighbors[P] = list(zip(chosen, weights))

        # Helper: shell matchings per layer
        # Shell-1: |Δ| = 1 inside CAS; alternate parity by layer to get a matching
        # Shell-2: |Δ| = 2; alternate parity
        # Shell-3: |Δ| = 3 (enabled only if use_shell3)
        def shell_pairs_in_layer(delta: int, layer: int) -> List[Tuple[int, int]]:
            pairs: List[Tuple[int, int]] = []
            if self.mCAS < delta + 1:
                return pairs
            start = (layer + delta) % 2  # simple parity alternation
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

        # Cross-shell mixer: use a sparse matching of |Δ| = 2 with opposite parity to shell-2
        self.cross_pairs_per_layer: Dict[int, List[Tuple[int, int]]] = {}
        for ell in range(self.L):
            opp_layer = ell + 1  # parity shift
            self.cross_pairs_per_layer[ell] = shell_pairs_in_layer(2, opp_layer)

        # Parameter indexing plan
        self._idx_gem: List[Tuple[int, int, int, int]] = []  # (gamma_idx, delta_idx, ok, vk)
        self._idx_jastrow: List[int] = []  # lambda per bin
        self._idx_bridge: Dict[int, Tuple[int, int]] = {}  # P -> (Theta_idx, Lambda_idx)
        self._idx_UB: Dict[int, List[int]] = {}  # layer -> [phi indices for even then odd bonds]
        self._idx_UA: Dict[int, List[int]] = {}  # layer -> [theta indices for even then odd bonds]
        self._idx_pair_eta: Dict[int, Dict[int, int]] = {}  # layer -> {shell: eta_idx}
        self._idx_pair_zeta: Dict[int, Dict[int, int]] = {}  # layer -> {shell: zeta_idx}
        self._idx_cross: Dict[int, int] = {}  # layer -> kappa_idx

        # Build indices in deterministic order
        next_idx = 0

        # Geminal: build Kref occupied-virtual pairs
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

        # Jastrow lambdas (shared across layers), BJ bins
        for _ in range(self.BJ):
            self._idx_jastrow.append(next_idx)
            next_idx += 1

        # Bridge parameters per CAS orbital
        for P in self.cas_orbs:
            th_idx = next_idx
            la_idx = next_idx + 1
            self._idx_bridge[P] = (th_idx, la_idx)
            next_idx += 2

        # Layered sections
        n_bonds_per_layer = len(self.even_bonds) + len(self.odd_bonds)
        for ell in range(self.L):
            # UB
            ub_indices: List[int] = []
            for _ in self.even_bonds:
                ub_indices.append(next_idx)
                next_idx += 1
            for _ in self.odd_bonds:
                ub_indices.append(next_idx)
                next_idx += 1
            self._idx_UB[ell] = ub_indices

            # Upair2 per shell (shared angle across all pairs in that shell)
            self._idx_pair_eta[ell] = {}
            self._idx_pair_zeta[ell] = {}
            for shell in (1, 2, 3):
                if shell == 3 and not self.use_shell3:
                    continue
                if len(self.shell_pairs_per_layer[ell][shell]) == 0:
                    # still allocate to keep uniform parameterization per spec when possible
                    # but skip if no pairs at all; parameters would be redundant
                    continue
                self._idx_pair_eta[ell][shell] = next_idx
                self._idx_pair_zeta[ell][shell] = next_idx + 1
                next_idx += 2

            # Ucross
            self._idx_cross[ell] = next_idx
            next_idx += 1

            # UA
            ua_indices: List[int] = []
            for _ in self.even_bonds:
                ua_indices.append(next_idx)
                next_idx += 1
            for _ in self.odd_bonds:
                ua_indices.append(next_idx)
                next_idx += 1
            self._idx_UA[ell] = ua_indices

        self.n_params = next_idx  # total number of variational parameters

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
        if pa < self.n_qubits and qa < self.n_qubits:
            qml.IsingXX(phi=phi, wires=[pa, qa])
            qml.IsingYY(phi=phi, wires=[pa, qa])
        if pb < self.n_qubits and qb < self.n_qubits:
            qml.IsingXX(phi=phi, wires=[pb, qb])
            qml.IsingYY(phi=phi, wires=[pb, qb])

    def _apply_onsite_ZZ_pair(self, phi: float, p: int) -> None:
        pa, pb = self._wires_alpha(p), self._wires_beta(p)
        if pa < self.n_qubits and pb < self.n_qubits:
            qml.IsingZZ(phi=phi, wires=[pa, pb])

    def _apply_density_ZZ(self, phi: float, p: int, q: int) -> None:
        pa, qa = self._wires_alpha(p), self._wires_alpha(q)
        pb, qb = self._wires_beta(p), self._wires_beta(q)
        if pa < self.n_qubits and qa < self.n_qubits:
            qml.IsingZZ(phi=phi, wires=[pa, qa])
        if pb < self.n_qubits and qb < self.n_qubits:
            qml.IsingZZ(phi=phi, wires=[pb, qb])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ER-3S-CSM ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note: Do not reassign or modify 'params' itself.
        """
        # 0) Prepare RHF reference |Phi_RHF>
        occ_bits = [1 if i < 2 * self.nocc_spatial else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=np.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

        # 1) Geminal seed Ugem over top Kref occupied-virtual pairs
        for g_idx, d_idx, ok, vk in self._idx_gem:
            gamma = params[g_idx]
            delta = params[d_idx]
            # spin-restricted XY between (ok, vk)
            self._apply_spin_restricted_XY(phi=gamma, p=ok, q=vk)
            # on-site phases on ok and vk (alpha-beta ZZ)
            self._apply_onsite_ZZ_pair(phi=delta, p=ok)
            self._apply_onsite_ZZ_pair(phi=delta, p=vk)

        # Shared Jastrow lambdas
        j_lams = [params[idx] for idx in self._idx_jastrow]

        # 2) Macro-layers
        for ell in range(self.L):
            # UB: two disjoint matchings (even, odd)
            ub_list = self._idx_UB[ell]
            # even bonds
            k = 0
            for (p, q) in self.even_bonds:
                phi = params[ub_list[k]]
                self._apply_spin_restricted_XY(phi=phi, p=p, q=q)
                k += 1
            # odd bonds
            for (p, q) in self.odd_bonds:
                phi = params[ub_list[k]]
                self._apply_spin_restricted_XY(phi=phi, p=p, q=q)
                k += 1

            # UJ: spin-summed density-density with distance bins
            for wi, wj, b in self.jastrow_pairs:
                lam = j_lams[min(b, len(j_lams) - 1)]
                qml.IsingZZ(phi=lam, wires=[wi, wj])

            # Upair2: CAS paired-XY composite per shell (shared angles per shell)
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

            # Ubridge: couple each CAS orbital to selected environment neighbors
            for P in self.cas_orbs:
                th_idx, la_idx = self._idx_bridge[P]
                thetaP = params[th_idx]
                lambdaP = params[la_idx]
                for (Q, w) in self.bridge_neighbors[P]:
                    if w == 0.0:
                        continue
                    self._apply_spin_restricted_XY(phi=thetaP * w, p=P, q=Q)
                    self._apply_density_ZZ(phi=lambdaP * w, p=P, q=Q)

            # Ucross: cross-shell mixer as sparse |Δ|=2 matching
            kappa = params[self._idx_cross[ell]]
            for (P, Q) in self.cross_pairs_per_layer[ell]:
                self._apply_spin_restricted_XY(phi=kappa, p=P, q=Q)

            # UA: identity-preserving exchange analogous to UB
            ua_list = self._idx_UA[ell]
            k = 0
            for (p, q) in self.even_bonds:
                theta = params[ua_list[k]]
                self._apply_spin_restricted_XY(phi=theta, p=p, q=q)
                k += 1
            for (p, q) in self.odd_bonds:
                theta = params[ua_list[k]]
                self._apply_spin_restricted_XY(phi=theta, p=p, q=q)
                k += 1

            # UJ again
            for wi, wj, b in self.jastrow_pairs:
                lam = j_lams[min(b, len(j_lams) - 1)]
                qml.IsingZZ(phi=lam, wires=[wi, wj])
