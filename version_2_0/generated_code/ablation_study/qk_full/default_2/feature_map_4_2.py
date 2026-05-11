import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict, Optional


class PH4H_LRCM2_PB_QFM_v1(BaseFeatureMap):
    """PH4H-LRCM2-PB-QFM v1.0 (artifacted, reproducible canonical release).

    Four-head linear-angle feature map with two deterministic ancilla mixers and
    Latin-style coverage via structured permutations. Independent of qubit count.

    Defaults target a 10-qubit noiseless simulator with 8 data qubits + 2 ancillas.

    Args:
        n_qubits (int): total number of available qubits on the device.
        H (int, optional): number of heads. Defaults to 4.
        L (int, optional): number of logical layers per head. Defaults to 5.
        f (int, optional): support size per slot (top-f features). Defaults to 4.
        use_ancilla (bool, optional): enable ancilla mixers. Defaults to True.
        ancilla_count (int, optional): number of ancilla qubits (0-2 used). Defaults to 2.
        R_avail (int, optional): number of candidate projection rows per head. Defaults to 320.
        entangler_reps (int, optional): CZ ring repetitions per layer. Defaults to 3.
        delta1 (float, optional): mixer-1 angle scale for ancilla-0. Defaults to np.pi/3.
        delta2 (float, optional): mixer-1 angle scale for ancilla-1. Defaults to np.pi/5.
        delta1p (float, optional): mixer-2 angle scale for ancilla-0. Defaults to np.pi/4.
        delta2p (float, optional): mixer-2 angle scale for ancilla-1. Defaults to np.pi/6.
        gamma_schedule (Optional[List[float]], optional): per-layer RZ scales; if None, uses
            canonical [pi, pi/sqrt(2), pi, pi/sqrt(2), pi] truncated/repeated to L.
        eta_schedule (Optional[List[float]], optional): per-layer RX scales; if None, uses
            canonical [pi/2, 3pi/5, pi/2, 3pi/5, pi/2] truncated/repeated to L.
    """

    def __init__(
        self,
        n_qubits: int,
        H: int = 4,
        L: int = 5,
        f: int = 4,
        use_ancilla: bool = True,
        ancilla_count: int = 2,
        R_avail: int = 320,
        entangler_reps: int = 3,
        delta1: float = np.pi / 3,
        delta2: float = np.pi / 5,
        delta1p: float = np.pi / 4,
        delta2p: float = np.pi / 6,
        gamma_schedule: Optional[List[float]] = None,
        eta_schedule: Optional[List[float]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.H: int = int(H)
        self.L: int = int(L)
        self.f: int = int(max(1, f))
        self.use_ancilla: bool = bool(use_ancilla)
        self.ancilla_count: int = int(max(0, min(2, ancilla_count)))
        self.R_avail: int = int(max(2 * self.f, R_avail))
        self.entangler_reps: int = int(max(1, entangler_reps))
        self.delta1: float = float(delta1)
        self.delta2: float = float(delta2)
        self.delta1p: float = float(delta1p)
        self.delta2p: float = float(delta2p)

        # data/ancilla allocation
        self.input_dim: int = 80
        self.A: int = self.ancilla_count if self.use_ancilla else 0
        # ensure non-negative data qubits
        self.Q_data: int = max(0, self.n_qubits - self.A)
        if self.Q_data == 0:
            # force ancillas off if there is no room for data qubits
            self.A = 0
            self.use_ancilla = False
            self.Q_data = self.n_qubits

        # schedules (deterministic)
        self.gamma_schedule = self._make_schedule(
            schedule=gamma_schedule,
            canonical=[np.pi, np.pi / np.sqrt(2.0), np.pi, np.pi / np.sqrt(2.0), np.pi],
            L=self.L,
        )
        self.eta_schedule = self._make_schedule(
            schedule=eta_schedule,
            canonical=[np.pi / 2.0, 3.0 * np.pi / 5.0, np.pi / 2.0, 3.0 * np.pi / 5.0, np.pi / 2.0],
            L=self.L,
        )

        # deterministic sign pattern over features
        self.s_vec = np.array([1.0 if (j % 2 == 0) else -1.0 for j in range(self.input_dim)], dtype=float)

        # build candidate rows (near-ETF circulant/trig mix), diversify per head
        base_rows = self._build_trig_rows(R=self.R_avail, D=self.input_dim)
        self.F_heads: List[np.ndarray] = [self._diversify_head_rows(base_rows, h) for h in range(self.H)]

        # per-head coherence sorters and per-row top-f supports
        self.P_sorted_heads: List[np.ndarray] = []
        self.topf_heads: List[List[List[int]]] = []  # [h][row] -> indices list
        for h in range(self.H):
            Fh = self.F_heads[h]
            Gh = np.abs(Fh @ Fh.T)
            R = Fh.shape[0]
            c = (np.sum(Gh, axis=1) - 1.0) / max(1, R - 1)
            P_sorted = np.lexsort((np.arange(R, dtype=int), c))
            self.P_sorted_heads.append(P_sorted)
            # precompute top-f supports per row with lexicographic tie-break
            topf: List[List[int]] = []
            for r in range(R):
                row = Fh[r, :]
                order = np.lexsort((np.arange(self.input_dim, dtype=int), -np.abs(row)))
                idxs = order[: self.f].tolist()
                topf.append(idxs)
            self.topf_heads.append(topf)

    # -------------------- helpers --------------------
    def _make_schedule(self, schedule: Optional[List[float]], canonical: List[float], L: int) -> np.ndarray:
        if schedule is None or len(schedule) == 0:
            base = np.array(canonical, dtype=float)
        else:
            base = np.array(schedule, dtype=float)
        if len(base) >= L:
            return base[:L]
        # repeat deterministically to length L
        reps = int(np.ceil(L / len(base)))
        tiled = np.tile(base, reps)[:L]
        return np.array(tiled, dtype=float)

    def _build_trig_rows(self, R: int, D: int) -> np.ndarray:
        # deterministic near-ETF style rows using cos/sin at multiple frequencies and phases
        t = np.arange(D, dtype=float)
        rows = []
        for k in range(R):
            freq = 1 + (k % (D // 2))  # 1..D/2
            phase = 2.0 * np.pi * ((k * (k + 1)) % D) / float(D)
            if ((k // (D // 2)) % 2) == 0:
                v = np.cos(2.0 * np.pi * freq * (t / float(D)) + phase)
            else:
                v = np.sin(2.0 * np.pi * freq * (t / float(D)) + phase)
            v = v - np.mean(v)
            nrm = np.linalg.norm(v) + 1e-12
            rows.append(v / nrm)
        return np.asarray(rows, dtype=float)

    def _diversify_head_rows(self, F: np.ndarray, h: int) -> np.ndarray:
        G = F.copy()
        D = G.shape[1]
        if h % 4 == 1:
            G = G[:, ::-1]
        elif h % 4 == 2:
            G = np.roll(G, shift=13 % D, axis=1)
        elif h % 4 == 3:
            G = np.roll(G, shift=29 % D, axis=1)
            G[:, 1::2] *= -1.0
        # normalize rows (numerical safety)
        n = np.linalg.norm(G, axis=1, keepdims=True) + 1e-12
        return G / n

    def _row_for_slot(self, h: int, l: int, q: int, axis: str) -> int:
        # deterministic mapping into coherence-sorted pool
        # separate offsets for z/x to reduce reuse collisions
        R = self.R_avail
        base = h * self.L * max(1, self.Q_data) + l * max(1, self.Q_data) + q
        offset = 0 if axis == "z" else (R // 2)
        return int(self.P_sorted_heads[h][(base + offset) % R])

    def _angle_linear(self, Fh: np.ndarray, topf: List[List[int]], row: int, x: np.ndarray) -> float:
        idxs = topf[row]
        if len(idxs) == 0:
            return 0.0
        # sqrt(f) normalization and deterministic signs
        w = Fh[row, idxs] * self.s_vec[idxs]
        val = float(np.dot(w, x[idxs])) / np.sqrt(len(idxs))
        return val

    def _permute_wires(self, h: int, l: int) -> List[int]:
        # balanced wrap-and-shift with head-dependent reversal
        if self.Q_data <= 1:
            return list(range(self.Q_data))
        order = list(range(self.Q_data))
        if (h % 2) == 1:
            order = list(reversed(order))
        shift = (3 * h + 2 * l) % self.Q_data
        order = order[shift:] + order[:shift]
        return order

    def _apply_cz_ring(self, perm: List[int]) -> None:
        n = len(perm)
        if n <= 1:
            return
        for i in range(n):
            a = perm[i]
            b = perm[(i + 1) % n]
            if a != b:
                qml.CZ(wires=[a, b])

    def _ancilla_weights(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        # four deterministic sparse +/-1 weight vectors (w1,w2) and (w1',w2')
        def make_w(seed_shift: int) -> List[np.ndarray]:
            ws = []
            D = self.input_dim
            nz = 16  # sparsity
            base_idx = [(7 * (k + seed_shift) + 11) % D for k in range(nz)]
            alt_idx = [(13 * (k + seed_shift) + 5) % D for k in range(nz)]
            idx_sets = [base_idx, alt_idx]
            signs = [1, -1]
            for s, idxs in zip(signs, idx_sets):
                v = np.zeros(D, dtype=float)
                v[idxs] = s
                ws.append(v)
            return ws

        w_pair_1 = make_w(seed_shift=0)  # [w1, w2]
        w_pair_2 = make_w(seed_shift=3)  # [w1', w2']
        return w_pair_1, w_pair_2

    def _apply_mixer(self, anc_wires: List[int], deltas: List[float], weights: List[np.ndarray], x: np.ndarray) -> None:
        cnt = min(len(anc_wires), len(deltas), len(weights))
        x_flat = np.ravel(x).astype(float, copy=False)
        for i in range(cnt):
            a = anc_wires[i]
            w = np.ravel(weights[i]).astype(float, copy=False)
            l1 = float(np.sum(np.abs(w)))
            if l1 == 0.0:
                proj = 0.0
            else:
                proj = float(np.dot(w, x_flat) / l1)
            qml.Hadamard(wires=a)
            qml.RZ(phi=deltas[i] * proj, wires=a)
            qml.Hadamard(wires=a)

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the PH4H-LRCM2-PB-QFM v1.0 feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Expected input of shape (80,), got {x.shape}.")

        # assign ancilla wires at the end
        anc_wires = list(range(self.Q_data, self.Q_data + self.A)) if self.use_ancilla else []

        # initialize data qubits
        for w in range(self.Q_data):
            qml.Hadamard(wires=w)

        # initialize ancillas
        if self.use_ancilla and len(anc_wires) > 0:
            for a in anc_wires:
                qml.Hadamard(wires=a)

        # build ancilla weights (deterministic)
        (w1, w2), (w1p, w2p) = self._ancilla_weights()

        # M1 before pass-1
        if self.use_ancilla and len(anc_wires) > 0:
            deltas_1 = [self.delta1] + ([self.delta2] if len(anc_wires) >= 2 else [])
            # use the two vectors w1, w2 directly (not their scalar elements)
            weights_1 = [w1] + ([w2] if len(anc_wires) >= 2 else [])
            self._apply_mixer(anc_wires=anc_wires, deltas=deltas_1, weights=weights_1, x=x)

        # pass-1 encoders (all heads)
        for h in range(self.H):
            Fh = self.F_heads[h]
            topf = self.topf_heads[h]
            for l in range(self.L):
                # per-qubit linear angles
                for q in range(self.Q_data):
                    wire = (q + l + h) % max(1, self.Q_data) if self.Q_data > 0 else 0
                    # Z-axis
                    r_z = self._row_for_slot(h=h, l=l, q=q, axis="z")
                    ang_z = self.gamma_schedule[l] * self._angle_linear(Fh=Fh, topf=topf, row=r_z, x=x)
                    qml.RZ(phi=float(ang_z), wires=wire)
                    # X-axis
                    r_x = self._row_for_slot(h=h, l=l, q=q, axis="x")
                    ang_x = self.eta_schedule[l] * self._angle_linear(Fh=Fh, topf=topf, row=r_x, x=x)
                    qml.RX(phi=float(ang_x), wires=wire)
                # entanglers: CZ ring with deterministic permutation
                perm = self._permute_wires(h=h, l=l)
                for _ in range(self.entangler_reps):
                    self._apply_cz_ring(perm=perm)

        # M2 between pass-1 and pass-2
        if self.use_ancilla and len(anc_wires) > 0:
            deltas_2 = [self.delta1p] + ([self.delta2p] if len(anc_wires) >= 2 else [])
            # use the two vectors w1p, w2p directly
            weights_2 = [w1p] + ([w2p] if len(anc_wires) >= 2 else [])
            self._apply_mixer(anc_wires=anc_wires, deltas=deltas_2, weights=weights_2, x=x)

        # pass-2 encoders (all heads)
        for h in range(self.H):
            Fh = self.F_heads[h]
            topf = self.topf_heads[h]
            for l in range(self.L):
                for q in range(self.Q_data):
                    wire = (q + 2 * l + 1 + h) % max(1, self.Q_data) if self.Q_data > 0 else 0
                    r_z = self._row_for_slot(h=h, l=l, q=q, axis="z")
                    ang_z = self.gamma_schedule[l] * self._angle_linear(Fh=Fh, topf=topf, row=r_z, x=x)
                    qml.RZ(phi=float(ang_z), wires=wire)
                    r_x = self._row_for_slot(h=h, l=l, q=q, axis="x")
                    ang_x = self.eta_schedule[l] * self._angle_linear(Fh=Fh, topf=topf, row=r_x, x=x)
                    qml.RX(phi=float(ang_x), wires=wire)
                perm = self._permute_wires(h=h, l=l)
                for _ in range(self.entangler_reps):
                    self._apply_cz_ring(perm=perm)

        # no measurements
