import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Dict, List, Optional, Sequence, Tuple


class TriStrideStaggerAxisSkewRMK995FeatureMap(BaseFeatureMap):
    """TriStride‑Stagger‑AxisSkew‑RMK99.5 feature map (refined for QSVM).

    Linear, non-trainable embedding with dataset-aware percentile scaling and
    mixed CZ/CNOT echo shells. Device-agnostic via cyclic/co-prime assignment.

    Args:
        n_qubits (int): number of qubits (n >= 3 recommended; tuned for n=10).
        L (int, optional): number of layers (depth). Defaults to 3.
        percentile (float, optional): calibration percentile p in [99, 99.5]. Defaults to 99.5.
        angle_caps (Optional[Dict[str, float]], optional): absolute caps per gate class in radians.
            Defaults to {"pre": 0.95*pi, "A": 0.85*pi, "B": 0.85*pi, "post": 0.55*pi}.
        mc_samples (int, optional): Monte Carlo calibration samples if no dataset stats provided.
            Defaults to 2048.
        mu (float, optional): mutual-coherence cap used for masked-row screening. Defaults to 0.22.
        seed (int, optional): RNG seed for deterministic construction. Defaults to 11.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 3,
        percentile: float = 99.5,
        angle_caps: Optional[Dict[str, float]] = None,
        mc_samples: int = 2048,
        mu: float = 0.22,
        seed: int = 11,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = max(1, int(L))
        self.percentile: float = float(percentile)
        self.mc_samples: int = int(mc_samples)
        self.mu: float = float(mu)
        self.seed: int = int(seed)

        # per-gate-class absolute caps (bounded angles for stability)
        if angle_caps is None:
            self.angle_caps: Dict[str, float] = {
                "pre": 0.95 * math.pi,
                "A": 0.85 * math.pi,   # central rotations inside CZ echo shells
                "B": 0.85 * math.pi,   # central rotations inside CNOT echo shells
                "post": 0.55 * math.pi,
            }
        else:
            self.angle_caps = {
                "pre": float(angle_caps.get("pre", 0.95 * math.pi)),
                "A": float(angle_caps.get("A", 0.85 * math.pi)),
                "B": float(angle_caps.get("B", 0.85 * math.pi)),
                "post": float(angle_caps.get("post", 0.55 * math.pi)),
            }

        # layer-wise fixed scalars (dimensionless), decreasing with depth
        self.c_pre: np.ndarray = np.array([0.50, 0.45, 0.40], dtype=float)[: self.L]
        self.c_A: np.ndarray = np.array([0.34, 0.32, 0.30], dtype=float)[: self.L]
        self.c_B: np.ndarray = np.array([0.34, 0.32, 0.30], dtype=float)[: self.L]
        self.c_post: np.ndarray = np.array([0.22, 0.20, 0.18], dtype=float)[: self.L]

        # logical strides over 80-dim feature grid
        self.logical_strides: List[int] = [1, 2, 4]

        # deterministic RNG
        rng = np.random.default_rng(self.seed)

        # calibration set for percentile scaling (simulate from U[0,1] if not provided)
        X_cal = rng.random((self.mc_samples, 80))
        denom = np.percentile(np.abs(X_cal), self.percentile, axis=0)
        denom = np.clip(denom, 1e-6, None)
        self.S_diag: np.ndarray = 1.0 / denom  # S = diag(S_diag)

        # build structured finite-difference triad rows over 80-dim index grid
        triad_shapes = [
            np.array([-1.0, 0.0, 1.0], dtype=float),  # first-diff
            np.array([-1.0, 2.0, -1.0], dtype=float), # second-diff (sharpen)
            np.array([0.0, -1.0, 1.0], dtype=float),  # ramp-right
        ]
        rows: List[np.ndarray] = []
        anchors_per_stride = 16  # coverage of index grid
        for s in self.logical_strides:
            step = s
            for j in range(anchors_per_stride):
                o = (j * (80 // anchors_per_stride)) % 80
                for shape in triad_shapes:
                    r = np.zeros(80, dtype=float)
                    idxs = [((o + t * step) % 80) for t in range(3)]
                    r[idxs[0]] = shape[0]
                    r[idxs[1]] = shape[1]
                    r[idxs[2]] = shape[2]
                    # mean center and normalize
                    r = r - np.mean(r)
                    nr = np.linalg.norm(r)
                    if nr > 0:
                        rows.append(r / nr)
        if not rows:
            e0 = np.zeros(80, dtype=float); e0[0] = 1.0
            rows = [e0]
        self._rows: List[np.ndarray] = rows

        # RM/Kerdock-like mask bank via Walsh-Hadamard (size 128 -> truncate to 80)
        H = self._walsh_hadamard(128)
        masks_full = H.astype(float)
        masks = masks_full[:, :80]

        # greedy Hamming diversity selection
        target_mask_count = 256
        ham_thr = int(0.35 * 80)
        selected_masks: List[np.ndarray] = []
        for m in masks:
            if not selected_masks:
                selected_masks.append(m.copy())
                if len(selected_masks) >= target_mask_count:
                    break
                continue
            agree = [np.sum(np.sign(m) == np.sign(s)) for s in selected_masks]
            min_ham = 80 - max(agree)
            if min_ham >= ham_thr:
                selected_masks.append(m.copy())
                if len(selected_masks) >= target_mask_count:
                    break
        if not selected_masks:
            selected_masks = [np.ones(80, dtype=float)]

        # compose masked row candidates and screen by mutual coherence
        target_bank_size = max(256, 8 * self.n_qubits * self.L)
        composed: List[np.ndarray] = []
        for k in range(target_bank_size * 2):  # oversample before screening
            r = rows[k % len(rows)]
            m = selected_masks[(3 * k + 7) % len(selected_masks)]  # scramble index
            composed.append((r * m).astype(float))
        bank = self._mutual_coherence_screen(composed, mu=self.mu, target=target_bank_size)
        if len(bank) < target_bank_size // 2:
            bank = self._mutual_coherence_screen(composed, mu=0.40, target=target_bank_size)
        self.bank: np.ndarray = np.stack(bank, axis=0)  # (K,80)

        # precompute per-gate s_scales via percentile on masked projections
        Xc = X_cal * self.S_diag[None, :]
        self.s_scales: Dict[str, np.ndarray] = {}
        for g in ("pre", "A", "B", "post"):
            qs: List[float] = []
            for v in self.bank:
                dots = Xc @ v
                q = np.percentile(np.abs(dots), self.percentile)
                qs.append(float(max(q, 1e-8)))
            qs_arr = np.asarray(qs, dtype=float)
            self.s_scales[g] = (self.angle_caps[g] / qs_arr).astype(float)

    # -------------------- helpers --------------------
    @staticmethod
    def _walsh_hadamard(n: int) -> np.ndarray:
        assert (n & (n - 1)) == 0 and n > 0, "n must be a power of 2"
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        H = np.sign(H)
        H[H == 0] = 1.0
        return H

    @staticmethod
    def _mutual_coherence_screen(vectors: Sequence[np.ndarray], mu: float, target: int) -> List[np.ndarray]:
        sel: List[np.ndarray] = []
        mu = abs(float(mu))
        for v in vectors:
            v = np.asarray(v, dtype=float)
            nv = np.linalg.norm(v)
            if nv == 0:
                continue
            v = v / nv
            ok = True
            for u in sel:
                if abs(float(np.dot(v, u))) > mu:
                    ok = False
                    break
            if ok:
                sel.append(v)
                if len(sel) >= target:
                    break
        if not sel:
            sel = [np.asarray(vectors[0], dtype=float)]
        return sel

    @staticmethod
    def _coprime_step(n: int) -> int:
        for k in [3, 5, 7, 9, 11, 13, 17]:
            if math.gcd(k, n) == 1:
                return k
        for k in range(2, n):
            if math.gcd(k, n) == 1:
                return k
        return 1

    def _pairs_for_stride(self, n: int, step: int, offset: int) -> List[Tuple[int, int, int]]:
        if n <= 2:
            return []
        step = step % n
        if step == 0:
            step = n // 2 if n % 2 == 0 else max(1, n // 2)
        k = self._coprime_step(n)
        triplets: List[Tuple[int, int, int]] = []
        seen = set()
        for t in range(n):
            w0 = (offset + t * k) % n
            w1 = (w0 + step) % n
            w2 = (w1 + step) % n
            a, b = min(w0, w1), max(w0, w1)
            c, d = min(w1, w2), max(w1, w2)
            if (a, b) not in seen:
                seen.add((a, b))
                triplets.append((w0, w1, w2))
            if (c, d) not in seen:
                seen.add((c, d))
                if (w0, w1, w2) not in triplets:
                    triplets.append((w0, w1, w2))
        return triplets

    def _axis_pre(self, q: int, l: int) -> str:
        pattern = ["X", "Y", "Z", "Y"]
        return pattern[(q + 2 * l) % len(pattern)]

    def _axis_post(self, q: int, l: int) -> str:
        pattern = ["Z", "X", "Y", "X"]
        return pattern[(q + l) % len(pattern)]

    def _axis_skew_center(self, stride: int, q: int, l: int, shell: str) -> str:
        # axis skew: s=1 prefer X (2:1), s=2 balanced, s=4 prefer Y (2:1)
        if stride == 1:
            return "X" if ((q + 2 * l + (0 if shell == "A" else 1)) % 3 != 2) else "Y"
        if stride == 2:
            return "X" if ((q + l + (1 if shell == "A" else 0)) % 2 == 0) else "Y"
        # stride == 4
        return "Y" if ((q + 2 * l + (1 if shell == "A" else 0)) % 3 != 2) else "X"

    def _apply_rot(self, axis: str, angle: float, wire: int) -> None:
        if axis == "X":
            qml.RX(phi=angle, wires=wire)
        elif axis == "Y":
            qml.RY(phi=angle, wires=wire)
        else:
            qml.RZ(phi=angle, wires=wire)

    def _angle(self, l: int, q: int, g: str, x_scaled: np.ndarray, stride: Optional[int] = None) -> float:
        # deterministic indexing into bank using co-prime multipliers; include stride skew
        K = self.bank.shape[0]
        g_map = {"pre": 0, "A": 1, "B": 2, "post": 3}
        # stride influence for central shells
        s_off = {1: 17, 2: 29, 4: 37}
        base = 23 * l + 31 * q + 41 * g_map[g]
        if stride in s_off:
            base += s_off[stride]
        idx = base % K
        v = self.bank[idx]
        dot = float(np.dot(v, x_scaled))
        if g == "pre":
            c = self.c_pre[l]
        elif g == "A":
            c = self.c_A[l]
        elif g == "B":
            c = self.c_B[l]
        else:
            c = self.c_post[l]
        theta = c * float(self.s_scales[g][idx]) * dot
        cap = self.angle_caps[g]
        if theta > cap:
            theta = cap
        elif theta < -cap:
            theta = -cap
        return theta

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the TriStride‑Stagger‑AxisSkew‑RMK99.5 feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 80-d input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < 80:
            x = np.pad(x, (0, 80 - x.size), mode="constant")
        elif x.size > 80:
            x = x[:80]
        # fixed diagonal scaling (percentile-based)
        x_scaled = x * self.S_diag

        n = self.n_qubits
        if n < 1:
            return

        # derive device stride steps from logical strides
        wire_steps: List[int] = []
        for s in self.logical_strides:
            sw = s % n
            if sw == 0:
                sw = n // 2 if n % 2 == 0 else max(1, n // 2)
            if sw not in wire_steps:
                wire_steps.append(sw)
        # map back to logical stride for axis skew decisions
        logical_by_wire_step: Dict[int, int] = {}
        for s in self.logical_strides:
            sw = s % n
            if sw == 0:
                sw = n // 2 if n % 2 == 0 else max(1, n // 2)
            logical_by_wire_step[sw] = s

        for l in range(self.L):
            # Clifford twirl T_l
            for q in range(n):
                if ((q + l) % 2) == 0:
                    qml.H(wires=q)

            # pre single-qubit uploads
            for q in range(n):
                axis = self._axis_pre(q=q, l=l)
                theta = self._angle(l=l, q=q, g="pre", x_scaled=x_scaled)
                self._apply_rot(axis=axis, angle=theta, wire=q)

            # staggered central echo units per layer
            # odd layers (1-indexed): [CZ@1 -> CNOT@4 -> CZ@2]
            # even layers:             [CNOT@2 -> CZ@4 -> CNOT@1]
            if (l % 2) == 0:
                schedule: List[Tuple[str, int]] = [("A", 1), ("B", 4), ("A", 2)]
            else:
                schedule = [("B", 2), ("A", 4), ("B", 1)]

            for shell, logical_s in schedule:
                sw = logical_s % n
                if sw == 0:
                    sw = n // 2 if n % 2 == 0 else max(1, n // 2)
                stride_logic = logical_s  # for axis skew
                offset = (3 * l + 2 * sw + (1 if shell == "B" else 0)) % max(1, n)
                triplets = self._pairs_for_stride(n=n, step=sw, offset=offset)

                if shell == "A":  # CZ echo shell
                    # first CZ layer
                    for (w0, w1, w2) in triplets:
                        qml.CZ(wires=[w0, w1])
                        qml.CZ(wires=[w1, w2])
                    # central data rotations with axis skew
                    for q in range(n):
                        axis = self._axis_skew_center(stride=stride_logic, q=q, l=l, shell="A")
                        theta = self._angle(l=l, q=q, g="A", x_scaled=x_scaled, stride=stride_logic)
                        self._apply_rot(axis=axis, angle=theta, wire=q)
                    # echo CZ layer
                    for (w0, w1, w2) in triplets:
                        qml.CZ(wires=[w0, w1])
                        qml.CZ(wires=[w1, w2])
                else:  # shell == "B" (CNOT echo ladder)
                    # first CNOT ladder
                    for (w0, w1, w2) in triplets:
                        qml.CNOT(wires=[w0, w1])
                        qml.CNOT(wires=[w1, w2])
                    # central data rotations with complementary axis skew
                    for q in range(n):
                        axis = self._axis_skew_center(stride=stride_logic, q=q, l=l, shell="B")
                        theta = self._angle(l=l, q=q, g="B", x_scaled=x_scaled, stride=stride_logic)
                        self._apply_rot(axis=axis, angle=theta, wire=q)
                    # echo CNOT ladder
                    for (w0, w1, w2) in triplets:
                        qml.CNOT(wires=[w0, w1])
                        qml.CNOT(wires=[w1, w2])

            # post single-qubit uploads
            for q in range(n):
                axis = self._axis_post(q=q, l=l)
                theta = self._angle(l=l, q=q, g="post", x_scaled=x_scaled)
                self._apply_rot(axis=axis, angle=theta, wire=q)

            # inverse twirl T_l^†
            for q in range(n):
                if ((q + l) % 2) == 0:
                    qml.H(wires=q)
