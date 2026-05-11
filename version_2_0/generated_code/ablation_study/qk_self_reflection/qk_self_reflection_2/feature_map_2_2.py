import numpy as np
import pennylane as qml
from typing import Dict, List, Optional, Sequence, Tuple
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class BiXZZXFeatureMap(BaseFeatureMap):
    """BiX‑ZZ‑X: Bi‑Basis Sparse Head Coupler with Cross Head–Work Phasing.

    Fixed-depth, deterministic, non-trainable feature map. Angles are linear in x.

    - Work register: per-layer triple RX–RZ–RY encoders with deterministic CZ entanglers.
    - Ancilla mixer (bi-basis):
        H^m → single-ancilla RZ → RZZ on S_Z → H^m → RZZ on S_X → H^m → RZZ ancilla–work.
      RZZ blocks after H act effectively as XX couplers on ideal simulators.
    - Double controlled work-unitary C-U(x) applied before and after the mixer with
      head-dependent deterministic permutations to diversify entanglement.

    Defaults target stability on 10-qubit noiseless simulators.

    Args:
        n_qubits (int): total number of qubits (ancilla + work).
        layers (int, optional): number of encoder layers. Default: 4.
        ancilla_qubits (Optional[int], optional): number of ancillas. If None, choose
            deterministically (≤3) to keep 2^m modest. Default: None.
        fanin_local (int, optional): local window sparsity for encoder banks. Default: 3.
        fanin_global (int, optional): global stride sparsity for encoder banks. Default: 10.
        fanin_w (int, optional): ancilla single-phase sparsity. Default: 8.
        fanin_v (int, optional): ancilla pairwise Z-basis sparsity. Default: 10.
        fanin_vx (int, optional): ancilla pairwise X-basis sparsity. Default: 10.
        fanin_c (int, optional): ancilla–work sparsity per edge. Default: 5.
        eta (float, optional): RX scale. Default: np.pi/2.
        gamma (float, optional): RZ scale. Default: np.pi.
        kappa (float, optional): RY scale. Default: np.pi/np.sqrt(2).
        delta1 (float, optional): single ancilla RZ scale. Default: np.pi/3.
        delta2 (float, optional): ancilla pairwise Z-basis RZZ scale. Default: np.pi/6.
        delta3 (float, optional): ancilla pairwise X-basis (via H sandwich) scale. Default: np.pi/8.
        delta4 (float, optional): ancilla–work RZZ scale. Default: np.pi/12.
    """

    # Fixed design constants
    _N_FEATURES: int = 80
    _HADAMARD_SIZE: int = 128
    _ALPHA: int = 7
    _BETA: int = 11
    _GAMMA_AXIS: Tuple[int, int, int] = (13, 29, 47)  # axis-dependent start offsets for X,Z,Y
    _U1: int = 5  # head index multiplier for work entangler permutations
    _U2: int = 9  # layer index multiplier for work entangler permutations

    # Ancilla-work mapping constants (do not expose)
    _AW_GAMMA: int = 3
    _AW_H: int = 5

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        ancilla_qubits: Optional[int] = None,
        fanin_local: int = 3,
        fanin_global: int = 10,
        fanin_w: int = 8,
        fanin_v: int = 10,
        fanin_vx: int = 10,
        fanin_c: int = 5,
        eta: float = float(np.pi / 2.0),
        gamma: float = float(np.pi),
        kappa: float = float(np.pi / np.sqrt(2.0)),
        delta1: float = float(np.pi / 3.0),
        delta2: float = float(np.pi / 6.0),
        delta3: float = float(np.pi / 8.0),
        delta4: float = float(np.pi / 12.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = max(1, int(layers))
        self.N: int = self._N_FEATURES

        # choose ancilla count deterministically if not provided
        if ancilla_qubits is None:
            # keep 2^m manageable and ensure ≥1 work qubit
            m = min(3, max(1, self.n_qubits - 1))
        else:
            m = max(1, min(int(ancilla_qubits), self.n_qubits - 1))
        self.m: int = m
        self.Q: int = self.n_qubits - self.m

        # sparsity fan-ins
        self.f_s: int = max(1, int(fanin_local))
        self.f_l: int = max(1, int(fanin_global))
        self.f_w: int = max(1, int(fanin_w))
        self.f_v: int = max(1, int(fanin_v))
        self.f_vx: int = max(1, int(fanin_vx))
        self.f_c: int = max(1, int(fanin_c))

        # scales
        self.eta: float = float(eta)
        self.gamma: float = float(gamma)
        self.kappa: float = float(kappa)
        self.delta1: float = float(delta1)
        self.delta2: float = float(delta2)
        self.delta3: float = float(delta3)
        self.delta4: float = float(delta4)

        # deterministic Hadamard template
        self._walsh: np.ndarray = self._build_hadamard(self._HADAMARD_SIZE)

        # seed offset for coverage/correction
        self._seed_offset: int = 0

        # Build projection banks with coverage guarantee
        self._t_rows, self._s_rows, self._u_rows = self._build_triple_axis_rows_with_coverage()

        # Ancilla projection rows
        self._w_rows: List[np.ndarray] = self._build_ancilla_single_rows()
        self._vZ_rows: Dict[Tuple[int, int], np.ndarray] = self._build_ancilla_pair_rows(basis='Z')
        self._vX_rows: Dict[Tuple[int, int], np.ndarray] = self._build_ancilla_pair_rows(basis='X')
        self._p_rows: Dict[Tuple[int, int], np.ndarray] = self._build_ancilla_work_rows()

        # Work-register entangler expander shift
        self._work_r: int = self._co_prime_shift(self.Q, max(2, int(np.floor(np.sqrt(max(2, self.Q))))))

        # Ancilla graphs (circulant expanders) for Z and X basis
        self._SZ_edges: List[Tuple[int, int]] = self._build_ancilla_graph_edges(kind='Z')
        self._SX_edges: List[Tuple[int, int]] = self._build_ancilla_graph_edges(kind='X')
        # Ancilla–work edges
        self._AW_edges: List[Tuple[int, int]] = self._build_ancilla_work_edges()

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the BiX‑ZZ‑X feature map.
        The input data is a sample decomposed into 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        anc_wires = list(range(self.m))
        work_wires = list(range(self.m, self.m + self.Q))

        xN = self._prepare_x(x)

        # Precompute encoder angles (L,Q)
        angX = self.eta * self._proj_dot(self._t_rows, xN)
        angZ = self.gamma * self._proj_dot(self._s_rows, xN)
        angY = self.kappa * self._proj_dot(self._u_rows, xN)

        # Ancilla mixer angles
        phi = [self.delta1 * float(np.dot(w, xN)) for w in self._w_rows]
        thetaZ_pairs: Dict[Tuple[int, int], float] = {k: self.delta2 * float(np.dot(v, xN)) for k, v in self._vZ_rows.items()}
        thetaX_pairs: Dict[Tuple[int, int], float] = {k: self.delta3 * float(np.dot(v, xN)) for k, v in self._vX_rows.items()}
        psi_AW: Dict[Tuple[int, int], float] = {k: self.delta4 * float(np.dot(p, xN)) for k, p in self._p_rows.items()}

        # Work-unitary per head k with deterministic head-dependent permutations
        def work_unitary_for_head(k: int) -> None:
            for l in range(self.layers):
                # single-qubit rotations per work qubit
                for q in range(self.Q):
                    qwire = work_wires[q]
                    qml.RX(phi=float(angX[l, q]), wires=qwire)
                    qml.RZ(phi=float(angZ[l, q]), wires=qwire)
                    qml.RY(phi=float(angY[l, q]), wires=qwire)

                # entangling CZ rounds with head/layer-dependent circular offsets
                off1 = (k * self._U1 + l * self._U2) % max(1, self.Q)
                self._apply_cz_pairs(self._ring_pairs(self.Q, shift=1, offset=off1), work_wires)

                off2 = (k * self._U1 + l * self._U2 + 3) % max(1, self.Q)
                self._apply_cz_pairs(self._ring_pairs(self.Q, shift=2, offset=off2), work_wires)

                off3 = (k * self._U1 + l * self._U2 + 7) % max(1, self.Q)
                shifts = []
                if self.Q >= 3:
                    shifts = [self._work_r]
                    half = self.Q // 2
                    if half not in (0, 1, self._work_r) and half < self.Q:
                        shifts.append(half)
                self._apply_cz_pairs(self._circulant_pairs(self.Q, shifts=shifts, offset=off3), work_wires)

        def controlled_work_unitary(k: int) -> None:
            bits = [(k >> i) & 1 == 1 for i in range(self.m)]

            def apply_fun() -> None:
                work_unitary_for_head(k)

            qml.ctrl(apply_fun, control=anc_wires, control_values=bits)()

        # First C-U(x)
        for k in range(1 << self.m):
            controlled_work_unitary(k)

        # Bi-basis ancilla mixer M_bi(x)
        # Stage 1: H^m → RZ singles → RZZ on S_Z
        for a in range(self.m):
            qml.Hadamard(wires=anc_wires[a])
        for a in range(self.m):
            qml.RZ(phi=float(phi[a]), wires=anc_wires[a])
        for (a, b) in self._SZ_edges:
            theta = thetaZ_pairs.get((min(a, b), max(a, b))),
            qml.IsingZZ(phi=float(thetaZ_pairs[(min(a, b), max(a, b))]), wires=[anc_wires[a], anc_wires[b]])

        # Stage 2: H^m → RZZ on S_X (acts as XX in original basis)
        for a in range(self.m):
            qml.Hadamard(wires=anc_wires[a])
        for (a, b) in self._SX_edges:
            qml.IsingZZ(phi=float(thetaX_pairs[(min(a, b), max(a, b))]), wires=[anc_wires[a], anc_wires[b]])

        # Stage 3: H^m → sparse ancilla–work RZZ couplings
        for a in range(self.m):
            qml.Hadamard(wires=anc_wires[a])
        for (a, q) in self._AW_edges:
            qml.IsingZZ(phi=float(psi_AW[(a, q)]), wires=[anc_wires[a], work_wires[q]])

        # Second C-U(x)
        for k in range(1 << self.m):
            controlled_work_unitary(k)

    # --------------------------- Utilities ---------------------------
    def _prepare_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).ravel()
        if x.size == self.N:
            return x
        if x.size > self.N:
            return x[: self.N]
        out = np.zeros(self.N, dtype=float)
        out[: x.size] = x
        return out

    def _proj_dot(self, rows: np.ndarray, xN: np.ndarray) -> np.ndarray:
        L, Q, N = rows.shape
        return rows.reshape(L * Q, N).dot(xN).reshape(L, Q)

    # ---------------- Projection bank construction (deterministic) ----------------
    def _build_triple_axis_rows_with_coverage(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # try deterministic seed offsets to ensure coverage across all axes
        for seed in range(self.N):
            self._seed_offset = seed
            t, s, u = self._build_triple_axis_rows()
            cov = self._coverage_counts(t, s, u)
            if np.all(cov > 0):
                return t, s, u
        return self._build_triple_axis_rows()

    def _build_triple_axis_rows(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        L, Q, N = self.layers, self.Q, self.N
        t_rows = np.zeros((L, Q, N), dtype=float)
        s_rows = np.zeros((L, Q, N), dtype=float)
        u_rows = np.zeros((L, Q, N), dtype=float)
        for l in range(L):
            for q in range(Q):
                # X axis
                bank_x = 'local' if ((q + l + 0) % 2 == 0) else 'global'
                start_x = (self._ALPHA * q + self._BETA * l + self._GAMMA_AXIS[0] + self._seed_offset) % N
                row_idx_x = (l * Q + q)
                t = self._select_sparse(
                    base_row=self._template_row(row_idx_x), start=start_x,
                    f=(self.f_s if bank_x == 'local' else self.f_l), mode=bank_x
                )

                # Z axis (prefer disjoint with X)
                bank_z = 'local' if ((q + l + 1) % 2 == 0) else 'global'
                start_z = (self._ALPHA * q + self._BETA * l + self._GAMMA_AXIS[1] + self._seed_offset) % N
                row_idx_z = (l * Q + q + 97)
                s = self._select_sparse_disjoint(
                    base_row=self._template_row(row_idx_z), start=start_z,
                    f=(self.f_s if bank_z == 'local' else self.f_l), mode=bank_z,
                    avoid_support=self._support_indices(t)
                )

                # Y axis (prefer disjoint with X and Z)
                bank_y = 'local' if ((q + l + 2) % 2 == 0) else 'global'
                start_y = (self._ALPHA * q + self._BETA * l + self._GAMMA_AXIS[2] + self._seed_offset) % N
                row_idx_y = (l * Q + q + 193)
                avoid = self._support_indices(t) | self._support_indices(s)
                u = self._select_sparse_disjoint(
                    base_row=self._template_row(row_idx_y), start=start_y,
                    f=(self.f_s if bank_y == 'local' else self.f_l), mode=bank_y,
                    avoid_support=avoid
                )

                t_rows[l, q, :] = t
                s_rows[l, q, :] = s
                u_rows[l, q, :] = u
        return t_rows, s_rows, u_rows

    def _coverage_counts(self, t_rows: np.ndarray, s_rows: np.ndarray, u_rows: np.ndarray) -> np.ndarray:
        N = self.N
        cov = np.zeros(N, dtype=int)
        for arr in (t_rows, s_rows, u_rows):
            used = np.any(np.abs(arr) > 0, axis=(0, 1))
            cov += used.astype(int)
        return cov

    def _build_ancilla_single_rows(self) -> List[np.ndarray]:
        rows: List[np.ndarray] = []
        for a in range(self.m):
            start = (17 * a + 31 * (a + 1) + self._seed_offset) % self.N
            idx = 257 + 11 * a
            w = self._select_sparse(self._template_row(idx), start=start, f=self.f_w, mode='global')
            rows.append(w)
        return rows

    def _build_ancilla_pair_rows(self, basis: str = 'Z') -> Dict[Tuple[int, int], np.ndarray]:
        pairs: Dict[Tuple[int, int], np.ndarray] = {}
        for a in range(self.m):
            for b in range(a + 1, self.m):
                wa = self._w_rows[a]
                if basis == 'Z':
                    wb = self._w_rows[b]
                else:
                    # for X-basis, rotate wb index deterministically via circular shift of signs
                    shift = (13 * (a + 1) + 19 * (b + 1)) % self.N
                    wb = np.roll(self._w_rows[b], shift)
                vec = self._xor_sparse_rows(wa, wb, target_f=(self.f_v if basis == 'Z' else self.f_vx))
                pairs[(a, b)] = vec
        return pairs

    def _build_ancilla_work_rows(self) -> Dict[Tuple[int, int], np.ndarray]:
        rows: Dict[Tuple[int, int], np.ndarray] = {}
        for a in range(self.m):
            # build per-connected-work-qubit rows only; others unused
            qs = self._aw_targets_for_a(a)
            for q in qs:
                start = (23 * a + 37 * q + self._seed_offset) % self.N
                idx = 401 + 7 * a + 3 * q
                p = self._select_sparse(self._template_row(idx), start=start, f=self.f_c, mode='global')
                rows[(a, q)] = p
        return rows

    # ---------------- Template and sparsification ----------------
    def _build_hadamard(self, n: int) -> np.ndarray:
        # n must be power of two
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _template_row(self, idx: int) -> np.ndarray:
        # Walsh row trimmed to N columns with deterministic sign flip schedule
        w_idx = idx % self._walsh.shape[0]
        row = self._walsh[w_idx, : self.N].astype(float)
        # ensure ±1 alphabet
        row[row == 0] = 1.0
        return row

    def _select_sparse(self, base_row: np.ndarray, start: int, f: int, mode: str) -> np.ndarray:
        N = self.N
        f = max(1, min(int(f), N))
        indices = self._pick_indices(N=N, start=start, f=f, mode=mode)
        vec = np.zeros(N, dtype=float)
        val = 1.0 / float(len(indices))
        for i in indices:
            sign = 1.0 if base_row[i % base_row.size] >= 0 else -1.0
            vec[i] = val * sign
        return vec

    def _select_sparse_disjoint(
        self,
        base_row: np.ndarray,
        start: int,
        f: int,
        mode: str,
        avoid_support: set,
    ) -> np.ndarray:
        N = self.N
        f = max(1, min(int(f), N))
        for rot in range(N):
            indices = self._pick_indices(N=N, start=(start + rot) % N, f=f, mode=mode)
            if len(set(indices) & avoid_support) == 0:
                vec = np.zeros(N, dtype=float)
                val = 1.0 / float(len(indices))
                for i in indices:
                    sign = 1.0 if base_row[i % base_row.size] >= 0 else -1.0
                    vec[i] = val * sign
                return vec
        return self._select_sparse(base_row, start=start, f=f, mode=mode)

    def _pick_indices(self, N: int, start: int, f: int, mode: str) -> List[int]:
        if mode == 'local':
            return [int((start + j) % N) for j in range(f)]
        # global equispaced with collision resolution
        step = max(1, N // f)
        idxs: List[int] = []
        cur = int(start % N)
        seen = set()
        while len(idxs) < f:
            if cur not in seen:
                idxs.append(cur)
                seen.add(cur)
            cur = (cur + step) % N
            if cur in seen:
                step = (step + 1) % N or 1
        return idxs

    def _support_indices(self, vec: np.ndarray) -> set:
        return set(np.nonzero(np.abs(vec) > 0)[0].tolist())

    def _xor_sparse_rows(self, w1: np.ndarray, w2: np.ndarray, target_f: int) -> np.ndarray:
        supp1 = self._support_indices(w1)
        supp2 = self._support_indices(w2)
        inter = supp1 & supp2
        symdiff = (supp1 | supp2) - inter
        cand_idx: List[int] = []
        cand_sign: List[int] = []
        # unique-only indices inherit parent sign
        for i in sorted(symdiff):
            sgn = 0
            if abs(w1[i]) > 0:
                sgn = int(np.sign(w1[i]))
            elif abs(w2[i]) > 0:
                sgn = int(np.sign(w2[i]))
            cand_idx.append(i)
            cand_sign.append(1 if sgn >= 0 else -1)
        # intersections use product of signs
        for i in sorted(inter):
            prod = int(np.sign(w1[i])) * int(np.sign(w2[i]))
            cand_idx.append(i)
            cand_sign.append(1 if prod >= 0 else -1)
        if len(cand_idx) == 0:
            return np.zeros(self.N, dtype=float)
        # subsample deterministically
        sel_pos = self._deterministic_subsample(list(range(len(cand_idx))), target=max(1, int(target_f)))
        vec = np.zeros(self.N, dtype=float)
        val = 1.0 / float(len(sel_pos))
        for p in sel_pos:
            j = cand_idx[p]
            vec[j] = val * float(cand_sign[p])
        return vec

    def _deterministic_subsample(self, items: List[int], target: int) -> List[int]:
        n = len(items)
        if n <= target:
            return list(range(n))
        step = max(1, n // target)
        out: List[int] = []
        cur = 0
        seen = set()
        while len(out) < target:
            if cur not in seen:
                out.append(cur)
                seen.add(cur)
            cur = (cur + step) % n
            if cur in seen:
                step = (step + 1) % n or 1
        return out

    # ---------------- Entanglement utilities (work register) ----------------
    def _ring_pairs(self, Q: int, shift: int, offset: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        edges = set()
        for i in range(Q):
            a = (i + offset) % Q
            b = (i + shift + offset) % Q
            if a == b:
                continue
            edges.add((min(a, b), max(a, b)))
        return sorted(list(edges))

    def _circulant_pairs(self, Q: int, shifts: Sequence[int], offset: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        edges = set()
        for s in shifts:
            s = int(abs(s)) % Q
            if s == 0:
                continue
            for i in range(Q):
                a = (i + offset) % Q
                b = (i + s + offset) % Q
                if a == b:
                    continue
                edges.add((min(a, b), max(a, b)))
        return sorted(list(edges))

    def _apply_cz_pairs(self, pairs: List[Tuple[int, int]], work_wires: List[int]) -> None:
        for a, b in pairs:
            qml.CZ(wires=[work_wires[a], work_wires[b]])

    def _co_prime_shift(self, Q: int, r0: int) -> int:
        if Q <= 2:
            return 1
        r = max(1, r0)
        for k in range(Q):
            cand = ((r + k) % Q) or 1
            if np.gcd(cand, Q) == 1 and cand not in (1, Q - 1):
                return cand
        return 1

    # ---------------- Ancilla graphs and ancilla–work edges ----------------
    def _build_ancilla_graph_edges(self, kind: str = 'Z') -> List[Tuple[int, int]]:
        m = self.m
        if m < 2:
            return []
        # choose generators deterministically and co-prime with m
        if kind == 'Z':
            base = [1, 3]
        else:
            base = [2, 5]
        gens: List[int] = []
        for g in base:
            gg = g % m
            if gg == 0:
                continue
            if np.gcd(gg, m) == 1 and gg not in gens and gg != m - gg:
                gens.append(gg)
        if len(gens) == 0:
            gens = [1]
        # build undirected circulant edges
        edges = set()
        for a in range(m):
            for g in gens:
                b = (a + g) % m
                if a == b:
                    continue
                edges.add((min(a, b), max(a, b)))
        return sorted(list(edges))

    def _aw_targets_for_a(self, a: int) -> List[int]:
        if self.Q == 0:
            return []
        q1 = (a * self._AW_GAMMA) % self.Q
        q2 = (a * self._AW_GAMMA + self._AW_H) % self.Q
        if q1 == q2:
            return [q1]
        return [q1, q2]

    def _build_ancilla_work_edges(self) -> List[Tuple[int, int]]:
        edges = set()
        for a in range(self.m):
            for q in self._aw_targets_for_a(a):
                edges.add((a, q))
        return sorted(list(edges))

