from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Dict, Optional, Set


class AfterPairDelocSU2(BaseVQEAnsatz):
    """AFTER–PairDeloc SU(2): Projected‑Commutator Orthogonal Sandwich Residuals
    with Controlled Scheduling (circuit structure only).

    Design choices:
    - JW ordering with spatial grouping: wires (2p -> pα, 2p+1 -> pβ).
    - Layer-1 overlapped SU(2) on nearest neighbors (untied per pair).
    - Residual pre/post sandwiches: exp(-i δα_k/2 P_{p_k q_k}) before Layer-2 and
      exp(+i δα_k/2 P_{p_k q_k}) after Layer-2; pairs selected deterministically
      with a degree cap Δ_max and greedy edge coloring (≤ Δ_max+1 colors).
    - Layer-2 distance-binned SU(2) with parameters A_d (pair), B_d (imbalance),
      executed for two non-overlapping matchings per distance (offsets 0 and 1).
    - Optional ZZ pair-locking with ζ_d following Layer-2.
    - Post delocalizer with fixed κ_d = κ0 * exp(-γ d) (not trainable).
    - Optional on-site Z phase layers.

    Only trainable parameters are contained in the single vector 'params'.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        distances (Optional[List[int]]): distances D for pair interactions. Default [1, 2, 4]
        k_add (Optional[int]): number of residual pairs to include. Default min(M//2, 8)
        delta_max (int): degree cap Δ_max for residual graph. Default 3
        chi_max (Optional[int]): optional maximum number of residual colors; if None, unset.
            If set, pairs are pruned to satisfy χ ≤ chi_max. Default 4
        use_zz_lock (bool): include ZZ pair-locking layer with ζ_d. Default True
        l_phi (int): number of terminal on-site phase layers. Default 1
        s_pair (float): scale factor for A_d angles in Layer-2. Default 1.0
        s_imb (float): scale factor for B_d angles in Layer-2. Default 1.0
        kappa0 (float): base delocalizer amplitude κ0. Default 0.02
        gamma (float): delocalizer decay κ_d = κ0 * exp(-γ d). Default 0.7
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        distances: Optional[List[int]] = None,
        k_add: Optional[int] = None,
        delta_max: int = 3,
        chi_max: Optional[int] = 4,
        use_zz_lock: bool = True,
        l_phi: int = 1,
        s_pair: float = 1.0,
        s_imb: float = 1.0,
        kappa0: float = 0.02,
        gamma: float = 0.7,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters only
        n_qubits_req = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if n_spin_orb is None or n_spin_orb <= 0:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb is None or n_spin_orb <= 0:
            n_spin_orb = n_qubits_req
        self.n_qubits = int(max(0, min(n_qubits_req, n_spin_orb)))
        if self.n_qubits % 2 == 1:
            self.n_qubits -= 1
        self.M_spatial = max(0, self.n_qubits // 2)

        n_e_act = self.hamiltonian.get_active_electrons()
        if n_e_act is None or n_e_act <= 0:
            n_e_act = self.hamiltonian.get_electrons()
        if n_e_act is None:
            n_e_act = 0
        self.n_electrons = int(max(0, min(n_e_act, self.n_qubits)))

        # Hyperparameters
        if distances is None:
            distances = [1, 2, 4]
        self.D: List[int] = [d for d in sorted(set(int(d) for d in distances if d >= 1)) if d < self.M_spatial]
        self.k_add_target = int(min(max(0, (self.M_spatial // 2) if k_add is None else k_add), max(0, self.M_spatial * (self.M_spatial - 1) // 2)))
        self.delta_max = max(1, int(delta_max)) if self.M_spatial >= 2 else 1
        self.chi_max = int(chi_max) if (chi_max is not None and chi_max > 0) else None
        self.use_zz_lock = bool(use_zz_lock)
        self.l_phi = max(0, int(l_phi))
        self.s_pair = float(s_pair)
        self.s_imb = float(s_imb)
        self.kappa0 = float(kappa0)
        self.gamma = float(gamma)

        # Pair sets
        self.O_ov: List[Tuple[int, int]] = self._pairs_for_distance(self.M_spatial, 1)
        # For Layer-2, we will execute both non-overlapping offsets per distance
        self.O2_even: Dict[int, List[Tuple[int, int]]] = {d: self._nonoverlapping_pairs_for_distance(self.M_spatial, d, 0) for d in self.D}
        self.O2_odd: Dict[int, List[Tuple[int, int]]] = {d: self._nonoverlapping_pairs_for_distance(self.M_spatial, d, 1) for d in self.D}

        # Residual selection with degree cap and greedy coloring
        candidate_pairs: List[Tuple[int, int]] = []
        for d in self.D:
            candidate_pairs.extend(self._pairs_for_distance(self.M_spatial, d))
        # Heuristic scoring: prefer shorter distances, preserve order
        scored = sorted(set(candidate_pairs), key=lambda pq: (abs(pq[0] - pq[1]), pq[0], pq[1]))
        self.residual_pairs: List[Tuple[int, int]] = self._select_residuals_degcapped(scored, self.k_add_target, self.delta_max)
        self.residual_colors: List[List[Tuple[int, int]]] = self._edge_coloring(self.residual_pairs, max_colors=(self.delta_max + 1))
        if self.chi_max is not None and len(self.residual_colors) > self.chi_max:
            # Prune lowest-utility edges (at end) until coloring fits chi_max
            pruned = list(self.residual_pairs)
            while True:
                colors = self._edge_coloring(pruned, max_colors=self.chi_max)
                if len(colors) <= self.chi_max:
                    self.residual_pairs = pruned
                    self.residual_colors = colors
                    break
                if not pruned:
                    self.residual_pairs = []
                    self.residual_colors = []
                    break
                pruned.pop()  # drop last

        # Fixed delocalizer amplitudes per distance
        self.kappa_d: Dict[int, float] = {d: self.kappa0 * qml.numpy.exp(-self.gamma * d) for d in self.D}

        # Parameter indexing
        self.idx_layer1: List[Tuple[int, int]] = []  # per (p,q) -> (alpha_idx, beta_idx)
        self.idx_layer2: Dict[int, Tuple[int, int]] = {}  # per d -> (A_d, B_d)
        self.idx_zeta: Dict[int, int] = {}  # per d -> zeta_d
        self.idx_residual: List[int] = []  # per residual pair -> δα_k
        self.idx_phi: List[List[int]] = []  # per phase layer -> indices per wire

        idx = 0
        # Layer-1 params
        for _ in self.O_ov:
            self.idx_layer1.append((idx, idx + 1))
            idx += 2
        # Layer-2 binned params
        for d in self.D:
            self.idx_layer2[d] = (idx, idx + 1)
            idx += 2
        # Residual δα_k params
        for _ in self.residual_pairs:
            self.idx_residual.append(idx)
            idx += 1
        # ZZ locking
        if self.use_zz_lock:
            for d in self.D:
                self.idx_zeta[d] = idx
                idx += 1
        # On-site phases
        for _ in range(self.l_phi):
            layer = []
            for _w in range(self.n_qubits):
                layer.append(idx)
                idx += 1
            self.idx_phi.append(layer)

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the AFTER–PairDeloc SU(2) circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameter vector of length n_params
        """
        # HF state preparation with grouped (pα, pβ)
        if self.n_qubits > 0:
            occ = qml.numpy.zeros(self.n_qubits, dtype=int)
            eleft = int(self.n_electrons)
            for p in range(self.M_spatial):
                if eleft <= 0:
                    break
                if eleft > 0:
                    occ[2 * p] = 1
                    eleft -= 1
                if eleft > 0:
                    occ[2 * p + 1] = 1
                    eleft -= 1
            qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

        # Wire helpers
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        # Microblocks
        def P_exchange(p: int, q: int, theta: float) -> None:
            qml.SingleExcitation(phi=theta, wires=[w_alpha(p), w_alpha(q)])
            qml.SingleExcitation(phi=theta, wires=[w_beta(p), w_beta(q)])

        def DeltaN_phase(p: int, q: int, beta: float) -> None:
            qml.RZ(phi=-beta / 2.0, wires=w_alpha(p))
            qml.RZ(phi=-beta / 2.0, wires=w_beta(p))
            qml.RZ(phi=beta / 2.0, wires=w_alpha(q))
            qml.RZ(phi=beta / 2.0, wires=w_beta(q))

        def SU2_block(p: int, q: int, a: float, b: float) -> None:
            P_exchange(p, q, a)
            DeltaN_phase(p, q, b)
            P_exchange(p, q, a)

        def ZZ_lock(p: int, q: int, zeta: float) -> None:
            qml.IsingZZ(phi=zeta, wires=[w_alpha(p), w_beta(p)])
            qml.IsingZZ(phi=zeta, wires=[w_alpha(q), w_beta(q)])
            qml.IsingZZ(phi=-zeta, wires=[w_alpha(p), w_beta(q)])
            qml.IsingZZ(phi=-zeta, wires=[w_alpha(q), w_beta(p)])

        # 1) Layer-1 overlapped SU(2) on nearest neighbors
        for (pair, (a_idx, b_idx)) in zip(self.O_ov, self.idx_layer1):
            p, q = pair
            SU2_block(p, q, params[a_idx], params[b_idx])

        # 2) Residual pre rounds (colored)
        for color_edges in self.residual_colors:
            for (p, q), th_idx in zip(color_edges, [self.idx_residual[self.residual_pairs.index(eq)] for eq in color_edges]):
                P_exchange(p, q, params[th_idx])

        # 3) Layer-2 distance-binned SU(2) with two offsets per distance
        for d, (A_idx, B_idx) in self.idx_layer2.items():
            A = self.s_pair * params[A_idx]
            B = self.s_imb * params[B_idx]
            for (p, q) in self.O2_even.get(d, []):
                SU2_block(p, q, A, B)
            for (p, q) in self.O2_odd.get(d, []):
                SU2_block(p, q, A, B)

        # 4) Optional ZZ pair-locking with ζ_d, on same pair sets
        if self.use_zz_lock:
            for d, z_idx in self.idx_zeta.items():
                zeta = params[z_idx]
                for (p, q) in self.O2_even.get(d, []):
                    ZZ_lock(p, q, zeta)
                for (p, q) in self.O2_odd.get(d, []):
                    ZZ_lock(p, q, zeta)

        # 5) Residual post rounds (inverse angles, same coloring)
        for color_edges in self.residual_colors:
            for (p, q), th_idx in zip(color_edges, [self.idx_residual[self.residual_pairs.index(eq)] for eq in color_edges]):
                P_exchange(p, q, -params[th_idx])

        # 6) Post delocalizer: exp(-i κ_d P_{p,p+d}) with fixed κ_d
        for d, kappa in self.kappa_d.items():
            for (p, q) in self._pairs_for_distance(self.M_spatial, d):
                P_exchange(p, q, 2.0 * kappa)  # since SingleExcitation(phi) = exp(-i phi/2 (XX+YY))

        # 7) Terminal on-site Z phases
        for layer in self.idx_phi:
            for w, idx_phi in enumerate(layer):
                qml.RZ(phi=params[idx_phi], wires=w)

    # ---------------------
    # Utilities
    # ---------------------
    @staticmethod
    def _pairs_for_distance(M: int, d: int) -> List[Tuple[int, int]]:
        if M <= 0 or d <= 0:
            return []
        return [(p, p + d) for p in range(0, M - d)]

    @staticmethod
    def _nonoverlapping_pairs_for_distance(M: int, d: int, start_offset: int = 0) -> List[Tuple[int, int]]:
        if M <= 0 or d <= 0:
            return []
        start = 0 if (start_offset % 2 == 0) else 1
        return [(p, p + d) for p in range(start, M - d, 2)]

    @staticmethod
    def _select_residuals_degcapped(
        candidates: List[Tuple[int, int]], k_add: int, delta_max: int
    ) -> List[Tuple[int, int]]:
        deg: Dict[int, int] = {}
        sel: List[Tuple[int, int]] = []
        for (p, q) in candidates:
            if len(sel) >= k_add:
                break
            dp = deg.get(p, 0)
            dq = deg.get(q, 0)
            if dp < delta_max and dq < delta_max:
                sel.append((p, q))
                deg[p] = dp + 1
                deg[q] = dq + 1
        return sel

    @staticmethod
    def _edge_coloring(edges: List[Tuple[int, int]], max_colors: Optional[int] = None) -> List[List[Tuple[int, int]]]:
        # Greedy edge coloring: assign smallest color not used by endpoints within that color
        colors: List[List[Tuple[int, int]]] = []
        for (u, v) in edges:
            placed = False
            for c in range(len(colors)):
                used_nodes: Set[int] = set()
                for (x, y) in colors[c]:
                    used_nodes.add(x)
                    used_nodes.add(y)
                if (u not in used_nodes) and (v not in used_nodes):
                    colors[c].append((u, v))
                    placed = True
                    break
            if not placed:
                if max_colors is not None and len(colors) >= max_colors:
                    # cannot place, skip this edge
                    continue
                colors.append([(u, v)])
        return colors
