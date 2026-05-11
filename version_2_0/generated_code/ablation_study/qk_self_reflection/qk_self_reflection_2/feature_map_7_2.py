import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict, Optional


class DBLiteHCWHOSshiftV3FeatureMap(BaseFeatureMap):
    """DB-Lite-HCW-HOSshift v3 feature map.

    Minimal-depth dual-basis walk with deterministic orthogonalized banks, Walsh masks,
    and a K-step topological ancilla tap. Angles are fixed linear functionals of x.
    Works for any qubit count; defaults target n_qubits=10 noiseless simulation.
    """

    D_FEATURES: int = 80  # fixed PCA dimension

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        n_heads: int = 8,
        ancilla_qubits: Optional[int] = None,
        bank_size: int = 128,
        k_tap_steps: int = 3,
        seed: int = 2025,
        # encoder scales (per-layer, conservative and decreasing)
        alpha_x: Optional[List[float]] = None,
        alpha_z: Optional[List[float]] = None,
        alpha_y: Optional[List[float]] = None,
        # mixer scales
        delta_c: float = np.pi / 6.0,    # ancilla coin RZ
        delta_cw: float = np.pi / 12.0,  # ancilla-work ZZ in Z-walk
        delta_aa: float = np.pi / 18.0,  # ancilla-ancilla ring ZZ
        beta_tap: float = np.pi / 32.0,  # edge ZZ in topological tap
        gamma_tap: float = np.pi / 28.0, # ancilla RZ in topological tap
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(max(1, depth))
        self.n_heads: int = int(max(1, n_heads))
        self.bank_size: int = int(max(32, bank_size))
        self.k_tap_steps: int = int(max(1, k_tap_steps if k_tap_steps % 2 == 1 else k_tap_steps + 1))
        self.seed: int = int(seed)

        # ancilla allocation (kept shallow)
        if ancilla_qubits is None:
            ancilla_qubits = max(1, self.n_qubits // 5)
        self.m_anc: int = int(max(0, min(ancilla_qubits, self.n_qubits - 1)))
        self.work_qubits: int = int(self.n_qubits - self.m_anc)

        # deterministic LCG for reproducibility
        self._lcg_state: int = (self.seed & 0xFFFFFFFF) or 1

        # encoder per-layer scaling schedules (bounded to |theta|<=pi under L1<=1 rows)
        if alpha_x is None:
            # θ^X ≈ (π/2) * c_l with c_l decreasing
            base = [1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0]
            alpha_x = [(np.pi / 2.0) * c for c in base][: self.depth]
        if alpha_z is None:
            # θ^Z ≈ π * c_l
            base = [1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0]
            alpha_z = [np.pi * c for c in base][: self.depth]
        if alpha_y is None:
            # θ^Y ≈ (π/√2) * c_l
            base = [1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0]
            alpha_y = [(np.pi / np.sqrt(2.0)) * c for c in base][: self.depth]
        self.alpha_x: List[float] = list(alpha_x) + [alpha_x[-1]] * (self.depth - len(alpha_x))
        self.alpha_z: List[float] = list(alpha_z) + [alpha_z[-1]] * (self.depth - len(alpha_z))
        self.alpha_y: List[float] = list(alpha_y) + [alpha_y[-1]] * (self.depth - len(alpha_y))

        # mixer/tap scales
        self.delta_c: float = float(delta_c)
        self.delta_cw: float = float(delta_cw)
        self.delta_aa: float = float(delta_aa)
        self.beta_tap: float = float(beta_tap)
        self.gamma_tap: float = float(gamma_tap)

        # build deterministic banks (t/s/u and mixer), orthogonal-conditioned and L1-bounded
        self._banks: Dict[str, np.ndarray] = self._build_banks()

        # Walsh/Hadamard head masks (Gray-indexed), fixed and deterministic
        self._head_masks: List[np.ndarray] = [self._walsh_mask(self.D_FEATURES, k) for k in range(self.n_heads)]

    # ================= deterministic helpers =================
    def _lcg_next(self) -> int:
        self._lcg_state = (1664525 * self._lcg_state + 1013904223) & 0xFFFFFFFF
        return self._lcg_state

    def _rand_int(self, low: int, high: int) -> int:
        if high <= low:
            return low
        r = self._lcg_next()
        return low + (r % (high - low))

    # ---------- Walsh/Hadamard mask (Gray index) ----------
    def _walsh_mask(self, D: int, k: int) -> np.ndarray:
        def popcount(x: int) -> int:
            c = 0
            while x:
                x &= x - 1
                c += 1
            return c
        g = k ^ (k >> 1)
        mask = np.empty(D, dtype=float)
        for i in range(D):
            # parity of bitwise AND between Gray code and (i+1)
            parity = popcount(g & (i + 1)) & 1
            mask[i] = -1.0 if parity else 1.0
        return mask

    # ---------- Candidate pool (Walsh + sparse) ----------
    def _walsh_row(self, D: int, idx: int) -> np.ndarray:
        # Walsh row with simple binary parity (non-Gray) for diversity
        row = np.empty(D, dtype=float)
        for i in range(D):
            parity = bin((idx & i)).count("1") & 1
            row[i] = -1.0 if parity else 1.0
        # L1 normalization to keep bounds
        row = row / np.sum(np.abs(row))
        return row

    def _sparse_row(self, D: int, fanin: int) -> np.ndarray:
        fanin = max(3, min(fanin, D))
        idxs = set()
        while len(idxs) < fanin:
            idxs.add(self._rand_int(0, D))
        r = np.zeros(D, dtype=float)
        for j in idxs:
            r[j] = 1.0 if self._rand_int(0, 2) == 1 else -1.0
        s = np.sum(np.abs(r))
        if s == 0:
            r[0] = 1.0
            s = 1.0
        return r / s

    def _candidate_pool(self, D: int, size: int) -> np.ndarray:
        cands: List[np.ndarray] = []
        # mix Walsh-derived and sparse candidates deterministically
        H = 1
        while (1 << H) < size + 1:
            H += 1
        # add Walsh rows
        for k in range(min(size, 1 << H)):
            cands.append(self._walsh_row(D, k))
        # add sparse with varying fan-in
        fanins = [3, 4, 5, 6, 7, 8, 9, 12]
        while len(cands) < size:
            f = fanins[self._rand_int(0, len(fanins))]
            cands.append(self._sparse_row(D, f))
        return np.stack(cands, axis=0)

    # ---------- Greedy low-coherence selection ----------
    def _low_coherence_select(self, pool: np.ndarray, B: int, mu_thresh: float = 0.25) -> np.ndarray:
        selected: List[np.ndarray] = []
        thresh = mu_thresh
        # iterate until we have B rows; relax threshold if needed
        while len(selected) < B:
            for r in pool:
                if len(selected) >= B:
                    break
                if not selected:
                    selected.append(r)
                    continue
                ok = True
                # use L2-based coherence proxy for selection (rows are L1-normed but it's fine)
                for u in selected[-min(32, len(selected)) :]:
                    coh = float(np.dot(r, u))
                    if abs(coh) > thresh:
                        ok = False
                        break
                if ok:
                    selected.append(r)
            if len(selected) < B:
                # relax threshold slightly and reshuffle pool deterministically via LCG rotation
                thresh = min(0.45, thresh + 0.03)
                shift = self._rand_int(0, len(pool))
                pool = np.roll(pool, shift=shift, axis=0)
        return np.stack(selected[:B], axis=0)

    # ---------- Orthogonal conditioning (whitening-like) ----------
    def _orthogonal_condition(self, rows: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        # rows shape: (B, D); compute G = rows rows^T and apply A = (G+eps I)^(-1/2)
        G = rows @ rows.T
        vals, vecs = np.linalg.eigh(G + eps * np.eye(G.shape[0]))
        inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, eps))) @ vecs.T
        cond_rows = inv_sqrt @ rows
        # L1 re-normalize each row to bound angles
        for i in range(cond_rows.shape[0]):
            s = np.sum(np.abs(cond_rows[i]))
            if s > 0:
                cond_rows[i] /= s
            else:
                cond_rows[i, 0] = 1.0
        return cond_rows

    def _build_bank_axis(self, D: int, B: int, pool_mult: int) -> np.ndarray:
        pool = self._candidate_pool(D=D, size=B * pool_mult)
        sel = self._low_coherence_select(pool=pool, B=B, mu_thresh=0.22)
        cond = self._orthogonal_condition(sel, eps=1e-6)
        return cond

    def _build_banks(self) -> Dict[str, np.ndarray]:
        D, B = self.D_FEATURES, self.bank_size
        # separate banks per axis for diversity; mixer reuses its own bank
        banks = {
            "t": self._build_bank_axis(D=D, B=B, pool_mult=3),
            "s": self._build_bank_axis(D=D, B=B, pool_mult=3),
            "u": self._build_bank_axis(D=D, B=B, pool_mult=3),
            "mixer": self._build_bank_axis(D=D, B=B, pool_mult=2),
        }
        return banks

    # ---------- masked projection (Walsh HOS) ----------
    def _masked_row(self, base_row: np.ndarray, head_idx: int) -> np.ndarray:
        m = self._head_masks[head_idx % self.n_heads]
        r = base_row * m
        s = np.sum(np.abs(r))
        if s > 0:
            r = r / s
        return r

    def _proj(self, row: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(row, x))

    # ================= circuit templates =================
    def _encoder_layer(self, x: np.ndarray, layer: int, work_wires: List[int], head_shift: int) -> None:
        Q = len(work_wires)
        if Q == 0:
            return
        B = self.bank_size
        # per-qubit RX-RZ-RY with masked rows
        for qi, w in enumerate(work_wires):
            h = (qi + head_shift) % self.n_heads
            idx_t = (7 * qi + 11 * layer + 5 * h) % B
            idx_s = (13 * qi + 17 * layer + 3 * h) % B
            idx_u = (19 * qi + 23 * layer + 2 * h) % B
            rx_row = self._masked_row(self._banks["t"][idx_t], h)
            rz_row = self._masked_row(self._banks["s"][idx_s], h)
            ry_row = self._masked_row(self._banks["u"][idx_u], h)
            thx = self.alpha_x[layer] * self._proj(rx_row, x)
            thz = self.alpha_z[layer] * self._proj(rz_row, x)
            thy = self.alpha_y[layer] * self._proj(ry_row, x)
            qml.RX(phi=thx, wires=w)
            qml.RZ(phi=thz, wires=w)
            qml.RY(phi=thy, wires=w)

        # deterministic CZ entangler pipeline and permutation
        self._cz_ring(work_wires)
        if Q > 3:
            self._permute_in_place(work_wires, stride=2 * layer + 1)
            self._cz_distance(work_wires, dist=2)
            self._permute_in_place(work_wires, stride=2 * layer + 3)

    def _cz_ring(self, wires: List[int]) -> None:
        Q = len(wires)
        if Q < 2:
            return
        for i in range(Q):
            qml.CZ(wires=[wires[i], wires[(i + 1) % Q]])

    def _cz_distance(self, wires: List[int], dist: int = 2) -> None:
        Q = len(wires)
        if Q < 2:
            return
        for i in range(Q):
            qml.CZ(wires=[wires[i], wires[(i + dist) % Q]])

    def _permute_in_place(self, wires: List[int], stride: int) -> None:
        # compute permutation by stride over indices; map to actual wire labels
        Q = len(wires)
        if Q <= 1:
            return
        s = stride if stride % 2 == 1 else stride + 1
        permuted = [wires[(i * s) % Q] for i in range(Q)]
        qml.Permute(permutation=permuted, wires=wires)
        # reflect new order in-place for subsequent layers
        wires[:] = permuted

    # ---------- Mixer: M(x) = M_aa · T_X · M_Z ----------
    def _mixer(self, x: np.ndarray, anc_wires: List[int], work_wires: List[int]) -> None:
        self._M_Z(x, anc_wires, work_wires)
        self._T_X(x, anc_wires, work_wires)
        self._M_aa(x, anc_wires)

    def _M_Z(self, x: np.ndarray, anc_wires: List[int], work_wires: List[int]) -> None:
        m, Q, B = len(anc_wires), len(work_wires), self.bank_size
        if m == 0:
            return
        for a in anc_wires:
            qml.Hadamard(wires=a)
        for step in range(2):
            # ancilla coins
            for ai, a in enumerate(anc_wires):
                idx = (31 * ai + 37 * step) % B
                r = self._banks["mixer"][idx]
                theta = self.delta_c * self._proj(r, x)
                qml.RZ(phi=theta, wires=a)
            # ancilla-work ZZ coins (sparse coverage)
            if Q > 0:
                # stride depends on m and step, ensures coverage diversity
                for ai, a in enumerate(anc_wires):
                    stride_w = max(1, Q // (2 + ai))
                    for t in range(0, Q, stride_w):
                        q = work_wires[(t + step + ai) % Q]
                        idx = (43 * ai + 47 * t + 53 * step) % B
                        r = self._banks["mixer"][idx]
                        phi = self.delta_cw * self._proj(r, x)
                        qml.IsingZZ(phi=phi, wires=[a, q])
            # shift approximation: CZ ring on work
            self._cz_ring(work_wires)
        for a in anc_wires:
            qml.Hadamard(wires=a)

    def _T_X(self, x: np.ndarray, anc_wires: List[int], work_wires: List[int]) -> None:
        m, Q, B = len(anc_wires), len(work_wires), self.bank_size
        if m == 0 or Q == 0:
            return
        # choose X-basis subset
        Wtap = [work_wires[i] for i in range(0, Q, 2)] if Q > 1 else [work_wires[0]]
        for w in Wtap:
            qml.Hadamard(wires=w)
        # K-step interleaving of ancilla RZ and ancilla–work ZZ edges
        for rstep in range(self.k_tap_steps):
            # ancilla phase
            for ai, a in enumerate(anc_wires):
                idx = (59 * ai + 61 * rstep + 7) % B
                pr = self._banks["mixer"][idx]
                phi = self.gamma_tap * self._proj(pr, x)
                qml.RZ(phi=phi, wires=a)
            # sparse ancilla–work edges (rotating stars)
            for ai, a in enumerate(anc_wires):
                # connect to two work nodes per ancilla per step if available
                if Q == 1:
                    idx = (67 * ai + 71 * rstep) % B
                    pr = self._banks["mixer"][idx]
                    th = self.beta_tap * self._proj(pr, x)
                    qml.IsingZZ(phi=th, wires=[a, work_wires[0]])
                else:
                    base = (ai + rstep) % Q
                    others = (base + 1) % Q
                    q1 = work_wires[base]
                    q2 = work_wires[others]
                    idx1 = (73 * ai + 79 * rstep + 3) % B
                    idx2 = (83 * ai + 89 * rstep + 5) % B
                    pr1 = self._banks["mixer"][idx1]
                    pr2 = self._banks["mixer"][idx2]
                    th1 = self.beta_tap * self._proj(pr1, x)
                    th2 = self.beta_tap * self._proj(pr2, x)
                    qml.IsingZZ(phi=th1, wires=[a, q1])
                    qml.IsingZZ(phi=th2, wires=[a, q2])
        for w in Wtap:
            qml.Hadamard(wires=w)

    def _M_aa(self, x: np.ndarray, anc_wires: List[int]) -> None:
        m, B = len(anc_wires), self.bank_size
        if m <= 1:
            return
        for ai in range(m):
            a = anc_wires[ai]
            b = anc_wires[(ai + 1) % m]
            idx = (97 * ai + 13) % B
            r = self._banks["mixer"][idx]
            phi = self.delta_aa * self._proj(r, x)
            qml.IsingZZ(phi=phi, wires=[a, b])

    # ================= main feature map =================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DB-Lite-HCW-HOSshift v3 feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x.ndim != 1 or x.shape[0] != self.D_FEATURES:
            raise ValueError(f"Expected x of shape ({self.D_FEATURES},), got {x.shape}")
        # clip to [0,1] as per data normalization policy
        x = np.clip(x.astype(float, copy=False), 0.0, 1.0)

        # wire partition
        anc_wires: List[int] = list(range(self.m_anc))
        work_wires: List[int] = list(range(self.m_anc, self.n_qubits))

        # first encoder stack
        head_shift = 0
        for l in range(self.depth):
            self._encoder_layer(x=x, layer=l, work_wires=work_wires, head_shift=head_shift)
            head_shift += 1

        # mixer block
        self._mixer(x=x, anc_wires=anc_wires, work_wires=work_wires)

        # second encoder stack
        for l in range(self.depth):
            self._encoder_layer(x=x, layer=l, work_wires=work_wires, head_shift=head_shift)
            head_shift += 1
