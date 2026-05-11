import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict
import math


class SS_HCW_Perm(BaseFeatureMap):
    """Split-Step Head-Conditioned Coin-Shift Walk with Deterministic Permutations and LCG banks.

    Shallow, sparse, deterministic feature map implementing head-conditioned encoders
    with a split-step mixer. Works for any number of qubits. Designed for 10-qubit
    simulators by default (m=2 ancilla, Q=n_qubits-m work qubits).

    Args:
        n_qubits (int): total number of qubits (ancilla + work)
        layers (int, optional): number of encoding layers L (<=3 recommended). Default: 3
        ancilla_qubits (int, optional): number of ancilla qubits m (heads H=2^m). Default: 2
        walk_steps (int, optional): number of split-steps (use 2 for split-step). Default: 2
        lambda_scale (float, optional): global input scaling λ. Default: 0.7
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        ancilla_qubits: int = 2,
        walk_steps: int = 2,
        lambda_scale: float = 0.7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = max(1, int(layers))
        self.m: int = max(0, int(ancilla_qubits))
        if self.m >= self.n_qubits:
            self.m = max(0, self.n_qubits - 1)
        self.walk_steps: int = max(1, int(walk_steps))
        self.lambda_scale: float = float(lambda_scale)

        # fixed design constants (conservative, anti-concentration aware)
        self.n_features: int = 80
        # encoder angle scales per axis
        self.alpha_X: float = np.pi / 2.0
        self.alpha_Z: float = np.pi
        self.alpha_Y: float = np.pi / math.sqrt(2.0)
        # per-layer cycle multipliers (deterministic)
        self.layer_cycle: List[float] = [1.0, 0.9, 1.1, 0.8]
        # mixer scales (two split steps typical)
        self.delta_c: List[float] = [np.pi / 6.0 for _ in range(self.walk_steps)]      # ancilla coins
        self.delta_cw: List[float] = [np.pi / 16.0 for _ in range(self.walk_steps)]    # ancilla-work couplings
        self.delta_aa: float = np.pi / 24.0  # weak ancilla-ancilla ring coupling

        # wires
        self.H: int = 1 << self.m if self.m > 0 else 1
        self.Q: int = self.n_qubits - self.m
        self.ancilla_wires: List[int] = list(range(self.m))
        self.work_wires: List[int] = list(range(self.m, self.n_qubits))

        # head shift stride for deterministic diversity among heads
        self.shift_stride: int = max(1, self.n_features // max(1, self.H))

        # LCG configuration
        self.fanins: List[int] = [3, 4, 9, 12]
        self.fanin_ratio: Dict[int, float] = {3: 0.30, 4: 0.30, 9: 0.20, 12: 0.20}
        self.coverage_M: int = 2

        # precompute deterministic banks/edges
        self._build_banks()

    # -------------------- deterministic LCG bank builder --------------------
    def _thue_morse_parity(self, k: int) -> int:
        return bin(k).count("1") & 1

    def _generate_candidates(
        self, *, fanins: List[int], n_features: int, limit_per_f: int, offset: int
    ) -> List[Tuple[np.ndarray, int, Tuple[int, int]]]:
        """Generate sparse candidate rows with ±1/f entries; l1-normalized to 1.
        Returns: list of (row, fanin, (start, step))
        """
        cands: List[Tuple[np.ndarray, int, Tuple[int, int]]] = []
        coprimes = [s for s in range(1, n_features) if math.gcd(s, n_features) == 1]
        if coprimes:
            r = offset % len(coprimes)
            coprimes = coprimes[r:] + coprimes[:r]
        for f in fanins:
            count = 0
            for step in coprimes:
                if count >= limit_per_f:
                    break
                start_rot = (offset * (f + 1)) % n_features
                for s in range(n_features):
                    start = (s + start_rot) % n_features
                    row = np.zeros(n_features, dtype=float)
                    for k in range(f):
                        idx = (start + k * step) % n_features
                        sign = 1.0 if ((self._thue_morse_parity(k + offset) ^ (f & 1)) == 0) else -1.0
                        row[idx] = sign / float(f)
                    cands.append((row, f, (start, step)))
                    count += 1
                    if count >= limit_per_f:
                        break
        return cands

    def _greedy_select(
        self,
        n_rows: int,
        *,
        fanins: List[int],
        ratio: Dict[int, float],
        n_features: int,
        coverage_M: int,
        offset: int,
    ) -> List[np.ndarray]:
        limit_per_f = max(n_features, 4 * n_features // max(1, len(fanins)))
        pool = self._generate_candidates(
            fanins=fanins, n_features=n_features, limit_per_f=limit_per_f, offset=offset
        )
        # target distribution across fan-ins
        target_per_f: Dict[int, int] = {}
        assigned = 0
        for f in fanins:
            t = int(round(ratio.get(f, 0.0) * n_rows))
            target_per_f[f] = t
            assigned += t
        rem = n_rows - assigned
        fi_sorted = sorted(fanins)
        i = 0
        while rem > 0 and fi_sorted:
            target_per_f[fi_sorted[i % len(fi_sorted)]] += 1
            rem -= 1
            i += 1

        selected: List[np.ndarray] = []
        selected_f: List[int] = []
        used = np.zeros(len(pool), dtype=bool)
        coverage = np.zeros(n_features, dtype=int)

        def coh(vec: np.ndarray) -> float:
            if not selected:
                return 0.0
            mmax = 0.0
            for r in selected:
                ip = float(np.sum(r * vec))
                mmax = max(mmax, abs(ip))
            return mmax

        while len(selected) < n_rows:
            feasible_f = {f for f in fanins if selected_f.count(f) < target_per_f[f]}
            best = (-1, float("inf"), (1 << 30, 1 << 30, 1 << 30), -1)
            # (gain, coherence, tie, idx)
            for idx, (row, f, meta) in enumerate(pool):
                if used[idx]:
                    continue
                if feasible_f and (f not in feasible_f):
                    continue
                nz = np.nonzero(row)[0]
                gain = int(sum(1 for i_feat in nz if coverage[i_feat] < coverage_M))
                c = coh(row)
                tie = (f, meta[0], meta[1])
                cand = (gain, c, tie, idx)
                if cand > best:
                    best = cand
            # relax if nothing feasible
            if best[3] < 0:
                for idx, _ in enumerate(pool):
                    if not used[idx]:
                        best = (0, float("inf"), (0, 0, 0), idx)
                        break
                if best[3] < 0:
                    break
            used[best[3]] = True
            row, f, _ = pool[best[3]]
            selected.append(row)
            selected_f.append(f)
            for i_feat in np.nonzero(row)[0]:
                coverage[i_feat] += 1
        return selected[:n_rows]

    def _assign_rows_layered(self, rows: List[np.ndarray], layers: int, Q: int) -> List[List[np.ndarray]]:
        out: List[List[np.ndarray]] = [[None for _ in range(Q)] for __ in range(layers)]  # type: ignore
        it = iter(rows)
        for l in range(layers):
            for q in range(Q):
                out[l][q] = next(it)
        return out

    def _build_banks(self) -> None:
        # build T,S,U rows for encoders (size layers*Q each)
        need = self.layers * max(0, self.n_qubits - self.m)
        self.T_rows: List[List[np.ndarray]] = []
        self.S_rows: List[List[np.ndarray]] = []
        self.U_rows: List[List[np.ndarray]] = []
        if need > 0:
            Tpool = self._greedy_select(
                need,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=0,
            )
            Spool = self._greedy_select(
                need,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=1,
            )
            Upool = self._greedy_select(
                need,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=2,
            )
            self.T_rows = self._assign_rows_layered(Tpool, self.layers, self.Q)
            self.S_rows = self._assign_rows_layered(Spool, self.layers, self.Q)
            self.U_rows = self._assign_rows_layered(Upool, self.layers, self.Q)
        else:
            self.T_rows = [[] for _ in range(self.layers)]
            self.S_rows = [[] for _ in range(self.layers)]
            self.U_rows = [[] for _ in range(self.layers)]

        # ancilla coin rows per step (for up to walk_steps)
        self.wc_rows: List[List[np.ndarray]] = []  # [j][a]
        for j in range(self.walk_steps):
            rows_j = self._greedy_select(
                self.m if self.m > 0 else 0,
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=3 + j,
            )
            self.wc_rows.append(rows_j)

        # ancilla-work coupling edges per step and feature rows
        self.edges_per_j: List[List[Tuple[int, int]]] = []
        self.p_rows_per_j: List[List[np.ndarray]] = []
        for j in range(self.walk_steps):
            edges: List[Tuple[int, int]] = []
            if self.m > 0 and self.Q > 0:
                for a in range(self.m):
                    # connect each ancilla to up to 2 distinct work qubits deterministically
                    # spread connections via co-prime stride
                    stride = max(1, (j + 1) * 3)
                    q1 = (a * stride + j) % self.Q
                    q2 = (a * stride + j + max(1, self.Q // 2 - 1)) % self.Q if self.Q > 1 else q1
                    edges.extend([(a, q1)])
                    if self.Q > 1:
                        edges.extend([(a, q2)])
            self.edges_per_j.append(edges)
            p_rows = self._greedy_select(
                len(edges),
                fanins=self.fanins,
                ratio=self.fanin_ratio,
                n_features=self.n_features,
                coverage_M=self.coverage_M,
                offset=7 + j,
            )
            self.p_rows_per_j.append(p_rows)

        # ancilla-ancilla weak ring rows
        self.v_rows: List[np.ndarray] = self._greedy_select(
            self.m if self.m > 0 else 0,
            fanins=self.fanins,
            ratio=self.fanin_ratio,
            n_features=self.n_features,
            coverage_M=self.coverage_M,
            offset=11,
        )

    # -------------------- helper functions --------------------
    def _shift_row(self, row: np.ndarray, shift: int) -> np.ndarray:
        if self.n_features <= 0:
            return row
        s = shift % self.n_features
        if s == 0:
            return row
        return np.roll(row, s)

    def _dot(self, row: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(row, x))

    def _head_bits(self, k: int) -> List[bool]:
        return [bool((k >> a) & 1) for a in range(self.m)]

    def _apply_sparse_entangler(self, controlled_cz, layer: int) -> None:
        # constant-degree entangler (<=2 per qubit per layer)
        Q = self.Q
        if Q < 2:
            return
        ww = self.work_wires
        if (layer % 3) == 0:
            # ring neighbors
            for i in range(Q):
                j = (i + 1) % Q
                controlled_cz(wires=[ww[i], ww[j]])
        elif (layer % 3) == 1:
            # distance-2 (non-wrapping where possible)
            for i in range(Q - 2):
                j = i + 2
                controlled_cz(wires=[ww[i], ww[j]])
        else:
            # stride-3 chords, no wrap to keep degree small
            for i in range(Q - 3):
                j = i + 3
                controlled_cz(wires=[ww[i], ww[j]])

    def _apply_head_encoder(self, k: int, x: np.ndarray) -> None:
        bits = self._head_bits(k)
        anc = self.ancilla_wires
        c_RX = qml.ctrl(qml.RX, control=anc, control_values=bits) if self.m > 0 else qml.RX
        c_RZ = qml.ctrl(qml.RZ, control=anc, control_values=bits) if self.m > 0 else qml.RZ
        c_RY = qml.ctrl(qml.RY, control=anc, control_values=bits) if self.m > 0 else qml.RY
        c_CZ = qml.ctrl(qml.CZ, control=anc, control_values=bits) if self.m > 0 else qml.CZ

        lam_x = self.lambda_scale * x
        shift = (k * self.shift_stride) % self.n_features if self.m > 0 else 0

        for l in range(self.layers):
            c0 = self.layer_cycle[(l + 0) % 4]
            c1 = self.layer_cycle[(l + 1) % 4]
            c2 = self.layer_cycle[(l + 2) % 4]
            for q_idx, w in enumerate(self.work_wires):
                t_row = self._shift_row(self.T_rows[l][q_idx], shift) if self.Q > 0 else None
                s_row = self._shift_row(self.S_rows[l][q_idx], shift) if self.Q > 0 else None
                u_row = self._shift_row(self.U_rows[l][q_idx], shift) if self.Q > 0 else None
                theta_x = self.alpha_X * c0 * (self._dot(t_row, lam_x) if t_row is not None else 0.0)
                theta_z = self.alpha_Z * c1 * (self._dot(s_row, lam_x) if s_row is not None else 0.0)
                theta_y = self.alpha_Y * c2 * (self._dot(u_row, lam_x) if u_row is not None else 0.0)
                c_RX(phi=theta_x, wires=w)
                c_RZ(phi=theta_z, wires=w)
                c_RY(phi=theta_y, wires=w)
            self._apply_sparse_entangler(c_CZ, l)

    def _apply_shift(self, step_index: int) -> None:
        # Deterministic ancilla-controlled permutations via SWAP tilings
        ww = self.work_wires
        if len(ww) < 2 or self.m == 0:
            return
        for a in range(self.m):
            c_SWAP = qml.ctrl(qml.SWAP, control=self.ancilla_wires[a])
            if (step_index % 2) == 0:
                # S1: neighbor swaps, offset depends on ancilla index
                start = a % 2
                pairs = [(i, i + 1) for i in range(start, len(ww) - 1, 2)]
            else:
                # S2: distance-2 swaps, two disjoint tilings by offset
                start = a % 2
                pairs = []
                for i in range(start, len(ww) - 2, 2):
                    j = i + 2
                    if j < len(ww):
                        pairs.append((i, j))
            for i, j in pairs:
                c_SWAP(wires=[ww[i], ww[j]])

    def _apply_coin(self, step_index: int, x: np.ndarray) -> None:
        if self.m == 0:
            return
        lam_x = self.lambda_scale * x
        # local ancilla phases
        for a in range(self.m):
            phi = self.delta_c[step_index] * self._dot(self.wc_rows[step_index][a], lam_x)
            qml.RZ(phi=phi, wires=self.ancilla_wires[a])
        # ancilla-work couplings via CPhase
        edges = self.edges_per_j[step_index]
        prows = self.p_rows_per_j[step_index]
        for idx, (a, q) in enumerate(edges):
            phi_cw = self.delta_cw[step_index] * self._dot(prows[idx], lam_x)
            qml.CPhase(phi=phi_cw, wires=[self.ancilla_wires[a], self.work_wires[q]])

    def _apply_mixer_split_step(self, x: np.ndarray) -> None:
        if self.m == 0:
            return
        # H^{⊗m}
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)
        # S_1 C_1, S_2 C_2 (split-step order inside the H sandwich)
        steps = min(self.walk_steps, 2)
        # by definition of split-step we apply step 0 then step 1
        for j in range(steps):
            self._apply_shift(step_index=j)
            self._apply_coin(step_index=j, x=x)
        # close with H^{⊗m}
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)
        # weak ancilla-ancilla ring coupling (CPhase)
        if self.m >= 2:
            for a in range(self.m):
                b = (a + 1) % self.m
                lam_x = self.lambda_scale * x
                phi_aa = self.delta_aa * self._dot(self.v_rows[a], lam_x)
                qml.CPhase(phi=phi_aa, wires=[self.ancilla_wires[a], self.ancilla_wires[b]])

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # normalize/reshape deterministically to 80-dim
        if x.ndim != 1:
            x = np.ravel(x)
        if x.shape[0] != self.n_features:
            if x.shape[0] > self.n_features:
                x = x[: self.n_features]
            else:
                x = np.pad(x, (0, self.n_features - x.shape[0]), mode="constant")
        x = x.astype(float, copy=False)

        # head-conditioned encoders (pre)
        if self.Q > 0:
            if self.m > 0:
                for k in range(self.H):
                    self._apply_head_encoder(k, x)
            else:
                # single-head fallback (no ancilla)
                self._apply_head_encoder(0, x)

        # split-step mixer
        if self.m > 0:
            self._apply_mixer_split_step(x)

        # head-conditioned encoders (post)
        if self.Q > 0:
            if self.m > 0:
                for k in range(self.H):
                    self._apply_head_encoder(k, x)
            else:
                self._apply_head_encoder(0, x)
