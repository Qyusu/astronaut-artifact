from typing import cast, List, Tuple, Optional, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
from math import pi


class STEPDMixAnsatz(BaseVQEAnsatz):
    """STEPD-Mix: Staggered-Twist Echoed Pair-Doubles with MP2-Edge Parametric Mixer

    - Builds occ/vir split from the Hamiltonian (active space if available).
    - Greedy disjoint matchings for dual backbones and top-K MP2-weighted edges for the mixer.
    - Per layer: intra-space XY relaxations, EPD gadgets on two backbones, echoed orbital-phase dressing,
      and a per-edge mixer with MP2-aligned reparameterization.

    Hyperparameters
    - depth (int): number of layers, default 2
    - rho_mix (float): mixer density to select K = round(rho_mix * n_occ) edges, default 2.0
    - theta_c (float): fixed EPD XY-coupler angle, default pi/4
    - weight_matrix (np.ndarray|None): optional (n_occ x n_vir) MP2-like weights; if None, computed heuristically/MP2-like
    - orbital_energies (np.ndarray|None): optional spatial orbital energies for MP2-like scoring
    - two_electron_integrals (np.ndarray|None): optional ERI tensor (chemist notation) for MP2-like scoring
    - mixer_top_k (int|None): optional explicit K; overrides rho_mix if provided
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 2,
        rho_mix: float = 2.0,
        theta_c: float = pi / 4,
        weight_matrix: Optional[np.ndarray] = None,
        orbital_energies: Optional[np.ndarray] = None,
        two_electron_integrals: Optional[np.ndarray] = None,
        mixer_top_k: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Determine system sizes via allowed API
        try:
            n_spin = int(self.hamiltonian.get_active_spin_orbitals())
            if n_spin <= 0:
                raise ValueError
        except Exception:
            try:
                n_spin = int(self.hamiltonian.get_spin_orbitals())
                if n_spin <= 0:
                    raise ValueError
            except Exception:
                n_spin = int(self.hamiltonian.get_n_qubits())

        try:
            nelec = int(self.hamiltonian.get_active_electrons())
            if nelec <= 0:
                raise ValueError
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())

        self.n_qubits = n_spin
        self.n_spatial = max(1, n_spin // 2)
        self.nelec = max(0, min(nelec, n_spin))

        # Closed-shell HF occ/vir split in spatial orbitals
        self.n_occ_spatial = min(self.nelec // 2, self.n_spatial)
        self.n_vir_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Spatial index lists
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Hyperparameters
        self.depth = max(0, int(depth))
        self.rho_mix = float(rho_mix)
        self.theta_c = float(theta_c)

        # Build MP2-like weights over occ×vir
        self.w_ov = self._build_weights(
            weight_matrix=weight_matrix,
            orbital_energies=orbital_energies,
            two_electron_integrals=two_electron_integrals,
        )

        # Select mixer edges and backbone matchings
        self.K = self._determine_top_k(mixer_top_k)
        self.E_ov: List[Tuple[int, int]] = self._build_top_k_edges(self.K)
        self.M1_map, self.M2_map = self._build_dual_backbone_matchings()

        # Parameter counting per layer:
        # 2 (gamma_occ, gamma_vir) + 2*n_occ (theta_p, chi_p) + 2 (phi_even, phi_odd)
        # + n_spatial (delta_k) + K (beta_pq) + 1 (global scale s)
        self.per_layer_params = 2 + 2 * self.n_occ_spatial + 2 + self.n_spatial + self.K + 1
        self.n_params = self.depth * self.per_layer_params

    def _determine_top_k(self, mixer_top_k: Optional[int]) -> int:
        n_occ = self.n_occ_spatial
        n_vir = self.n_vir_spatial
        total_edges = n_occ * n_vir
        if total_edges <= 0:
            return 0
        if mixer_top_k is not None:
            K = int(max(0, min(int(mixer_top_k), total_edges)))
        else:
            K = int(round(self.rho_mix * n_occ))
            K = int(max(0, min(K, total_edges)))
        return K

    def _build_weights(
        self,
        weight_matrix: Optional[np.ndarray],
        orbital_energies: Optional[np.ndarray],
        two_electron_integrals: Optional[np.ndarray],
    ) -> np.ndarray:
        n_occ = self.n_occ_spatial
        n_vir = self.n_vir_spatial
        if n_occ == 0 or n_vir == 0:
            return np.zeros((n_occ, n_vir), dtype=float)

        if weight_matrix is not None and np.array(weight_matrix).shape == (n_occ, n_vir):
            return np.array(weight_matrix, dtype=float).copy()

        # MP2-like magnitude if possible
        if orbital_energies is not None:
            eps = np.array(orbital_energies, dtype=float).reshape(-1)
            if eps.size >= self.n_spatial:
                denom = np.zeros((n_occ, n_vir), dtype=float)
                for p in range(n_occ):
                    for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                        denom[p, j] = abs(eps[q] - eps[p]) + 1e-8
                if two_electron_integrals is not None:
                    eri = np.array(two_electron_integrals, dtype=float)
                    num = np.zeros((n_occ, n_vir), dtype=float)
                    for p in range(n_occ):
                        for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                            g_pqpq = float(eri[p, q, p, q])
                            g_pqqp = float(eri[p, q, q, p])
                            num[p, j] = abs(g_pqpq - g_pqqp)
                else:
                    num = np.ones((n_occ, n_vir), dtype=float)
                return num / denom

        # Fallback heuristic: near-diagonal preference
        w = np.zeros((n_occ, n_vir), dtype=float)
        for p in range(n_occ):
            for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                d = abs((q - self.n_occ_spatial) - p)
                w[p, j] = 1.0 / (1.0 + d)
        return w

    def _build_top_k_edges(self, K: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int, float]] = []
        for p in range(self.n_occ_spatial):
            for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                edges.append((p, q, float(self.w_ov[p, j])))
        if K <= 0 or len(edges) == 0:
            return []
        edges.sort(key=lambda t: t[2], reverse=True)
        return [(p, q) for (p, q, _) in edges[:K]]

    def _greedy_matching(self, banned: set) -> Dict[int, int]:
        pairs: List[Tuple[int, int, float]] = []
        for p in range(self.n_occ_spatial):
            for j, q in enumerate(range(self.n_occ_spatial, self.n_spatial)):
                if (p, q) in banned:
                    continue
                pairs.append((p, q, float(self.w_ov[p, j])))
        pairs.sort(key=lambda t: t[2], reverse=True)
        used_p, used_q = set(), set()
        match: Dict[int, int] = {}
        for p, q, _ in pairs:
            if p in used_p or q in used_q:
                continue
            used_p.add(p)
            used_q.add(q)
            match[p] = q
            if len(match) == min(self.n_occ_spatial, self.n_vir_spatial):
                break
        return match

    def _build_dual_backbone_matchings(self) -> Tuple[Dict[int, int], Dict[int, int]]:
        banned: set = set()
        M1 = self._greedy_matching(banned)
        banned.update(M1.items())
        M2 = self._greedy_matching(banned)
        return M1, M2

    @staticmethod
    def _alpha(spatial: int) -> int:
        return 2 * spatial

    @staticmethod
    def _beta(spatial: int) -> int:
        return 2 * spatial + 1

    def _u_xy_pair(self, i_spatial: int, j_spatial: int, theta: qml.numpy.ndarray) -> None:
        ia, ja = self._alpha(i_spatial), self._alpha(j_spatial)
        ib, jb = self._beta(i_spatial), self._beta(j_spatial)
        qml.IsingXY(phi=-2.0 * theta, wires=[ia, ja])
        qml.IsingXY(phi=-2.0 * theta, wires=[ib, jb])

    def _u_txy_pair(self, i_spatial: int, j_spatial: int, theta: qml.numpy.ndarray, phi: qml.numpy.ndarray) -> None:
        ia, ja = self._alpha(i_spatial), self._alpha(j_spatial)
        ib, jb = self._beta(i_spatial), self._beta(j_spatial)
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        qml.IsingXX(phi=theta * c, wires=[ia, ja])
        qml.PauliRot(theta=theta * s, pauli_word="YY", wires=[ia, ja])
        qml.IsingXX(phi=theta * c, wires=[ib, jb])
        qml.PauliRot(theta=theta * s, pauli_word="YY", wires=[ib, jb])

    @staticmethod
    def _rzz_same_spatial(spatial: int, kappa: qml.numpy.ndarray) -> None:
        a = 2 * spatial
        b = 2 * spatial + 1
        qml.IsingZZ(phi=kappa, wires=[a, b])

    def _apply_hf_state(self) -> None:
        for w in range(self.nelec):
            qml.PauliX(wires=w)

    @staticmethod
    def _disjoint_pairs(indices: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(indices) - 1, 2):
            pairs.append((indices[k], indices[k + 1]))
        return pairs

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the STEPD-Mix ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), ordered per-layer as:
                [gamma_occ, gamma_vir,
                 theta_p (p=0..n_occ-1), chi_p (p=0..n_occ-1) interleaved as (theta_p, chi_p) per p,
                 phi_even, phi_odd,
                 delta_k (k=0..n_spatial-1),
                 beta_edge (for K edges in E_ov order),
                 s]
        """
        # Prepare HF reference
        self._apply_hf_state()

        if self.depth == 0:
            return

        for layer in range(self.depth):
            base = layer * self.per_layer_params
            idx = base

            # Intra-space
            gamma_occ = params[idx]; idx += 1
            gamma_vir = params[idx]; idx += 1

            # Per-occupied shared backbone parameters
            theta_list: List[qml.numpy.ndarray] = []
            chi_list: List[qml.numpy.ndarray] = []
            for _p in range(self.n_occ_spatial):
                theta_list.append(params[idx]); idx += 1
                chi_list.append(params[idx]); idx += 1

            # Staggered twists
            phi_even = params[idx]; idx += 1
            phi_odd = params[idx]; idx += 1

            # Orbital-phase dressing deltas per spatial orbital
            deltas: List[qml.numpy.ndarray] = []
            for _k in range(self.n_spatial):
                deltas.append(params[idx]); idx += 1

            # Mixer per-edge corrections and global scale
            beta_edges: List[qml.numpy.ndarray] = []
            for _e in range(self.K):
                beta_edges.append(params[idx]); idx += 1
            s_global = params[idx]; idx += 1

            # 1) Intra-space relaxations (XY on disjoint pairs)
            for (i, j) in self._disjoint_pairs(self.occ_spatial):
                self._u_xy_pair(i_spatial=i, j_spatial=j, theta=gamma_occ)
            for (u, v) in self._disjoint_pairs(self.vir_spatial):
                self._u_xy_pair(i_spatial=u, j_spatial=v, theta=gamma_vir)

            # Helper: parity-based twist
            def twist_for_p(p: int) -> qml.numpy.ndarray:
                return phi_even if (p % 2 == 0) else phi_odd

            # 2) Backbone M1: EPD + TXY
            for p in range(self.n_occ_spatial):
                q1 = self.M1_map.get(p, None)
                if q1 is None:
                    continue
                chi_p = chi_list[p]
                self._rzz_same_spatial(spatial=p, kappa=+0.5 * chi_p)
                self._rzz_same_spatial(spatial=q1, kappa=+0.5 * chi_p)
                self._u_xy_pair(i_spatial=p, j_spatial=q1, theta=self.theta_c)
                self._rzz_same_spatial(spatial=p, kappa=-0.5 * chi_p)
                self._rzz_same_spatial(spatial=q1, kappa=-0.5 * chi_p)
                self._u_txy_pair(i_spatial=p, j_spatial=q1, theta=theta_list[p], phi=twist_for_p(p))

            # 3) Echoed orbital-phase dressing + MP2-edge mixer
            # Pre-phase
            for k_sp in range(self.n_spatial):
                qml.RZ(phi=+0.5 * deltas[k_sp], wires=self._alpha(k_sp))
                qml.RZ(phi=+0.5 * deltas[k_sp], wires=self._beta(k_sp))
            # Mixer
            for e_idx, (p, q) in enumerate(self.E_ov):
                # Map (p,q) to weight index j for vir
                j = q - self.n_occ_spatial
                w_pq = 0.0
                if 0 <= p < self.n_occ_spatial and 0 <= j < self.n_vir_spatial:
                    w_pq = float(self.w_ov[p, j])
                alpha_edge = s_global * w_pq + (beta_edges[e_idx] if e_idx < len(beta_edges) else 0.0)
                self._u_xy_pair(i_spatial=p, j_spatial=q, theta=alpha_edge)
            # Post-phase (inverse)
            for k_sp in range(self.n_spatial):
                qml.RZ(phi=-0.5 * deltas[k_sp], wires=self._alpha(k_sp))
                qml.RZ(phi=-0.5 * deltas[k_sp], wires=self._beta(k_sp))

            # 4) Backbone M2: shared params
            for p in range(self.n_occ_spatial):
                q2 = self.M2_map.get(p, None)
                if q2 is None:
                    continue
                chi_p = chi_list[p]
                self._rzz_same_spatial(spatial=p, kappa=+0.5 * chi_p)
                self._rzz_same_spatial(spatial=q2, kappa=+0.5 * chi_p)
                self._u_xy_pair(i_spatial=p, j_spatial=q2, theta=self.theta_c)
                self._rzz_same_spatial(spatial=p, kappa=-0.5 * chi_p)
                self._rzz_same_spatial(spatial=q2, kappa=-0.5 * chi_p)
                self._u_txy_pair(i_spatial=p, j_spatial=q2, theta=theta_list[p], phi=twist_for_p(p))
