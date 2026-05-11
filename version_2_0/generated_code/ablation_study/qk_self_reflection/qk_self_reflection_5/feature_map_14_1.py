import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Dict, List, Optional, Sequence, Tuple


class MSMAMixEchoRMK995RefinedFeatureMap(BaseFeatureMap):
    """MSMA‑MixEcho‑RMK99.5 (refined) feature map.

    Linear, non-trainable embedding using dataset-aware percentile scaling (simulated
    by Monte Carlo if no calibration set is provided). Mixed-echo entangling shells
    with deterministic, device-agnostic tiling.

    Args:
        n_qubits (int): Number of qubits (works for any n >= 3; tuned for n=10).
        L (int, optional): Number of layers (depth). Defaults to 3.
        percentile (float, optional): Calibration percentile p in [99, 99.5]. Defaults to 99.5.
        angle_caps (Optional[Dict[str, float]], optional): Per-gate-class absolute cap in radians
            used for percentile scaling. Defaults to {"pre": 0.95*pi, "A": 0.85*pi, "B": 0.85*pi, "post": 0.55*pi}.
        mc_samples (int, optional): Monte Carlo calibration samples if no dataset stats provided.
            Defaults to 2048.
        mu (float, optional): Mutual coherence cap for masked-row bank screening. Defaults to 0.22.
        seed (int, optional): RNG seed for deterministic construction. Defaults to 7.

    Notes:
        - All parameters are fixed (non-trainable). Angles are linear in x.
        - Uses all 80 PCA coordinates via masked linear projections.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 3,
        percentile: float = 99.5,
        angle_caps: Optional[Dict[str, float]] = None,
        mc_samples: int = 2048,
        mu: float = 0.22,
        seed: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = max(1, int(L))
        self.percentile: float = float(percentile)
        self.mc_samples: int = int(mc_samples)
        self.mu: float = float(mu)
        self.seed: int = int(seed)

        # per-gate-class absolute caps (kept conservative to bound phases)
        if angle_caps is None:
            self.angle_caps: Dict[str, float] = {
                "pre": 0.95 * math.pi,
                "A": 0.85 * math.pi,
                "B": 0.85 * math.pi,
                "post": 0.55 * math.pi,
            }
        else:
            self.angle_caps = {
                "pre": float(angle_caps.get("pre", 0.95 * math.pi)),
                "A": float(angle_caps.get("A", 0.85 * math.pi)),
                "B": float(angle_caps.get("B", 0.85 * math.pi)),
                "post": float(angle_caps.get("post", 0.55 * math.pi)),
            }

        # layer-wise gate-class scalars (dimensionless factors in [0,1])
        # chosen to balance expressivity and conditioning; decreasing with depth
        self.c_pre: np.ndarray = np.array([0.50, 0.45, 0.40], dtype=float)[: self.L]
        self.c_A: np.ndarray = np.array([0.35, 0.33, 0.31], dtype=float)[: self.L]
        self.c_B: np.ndarray = np.array([0.35, 0.33, 0.31], dtype=float)[: self.L]
        self.c_post: np.ndarray = np.array([0.22, 0.20, 0.18], dtype=float)[: self.L]

        # logical stride family on 80-dim grid; mapped to device modulo n later
        self.logical_strides: List[int] = [1, 80 // 3, 80 // 2]

        # build deterministic, device-agnostic ingredients
        rng = np.random.default_rng(self.seed)

        # S = diag(s_j) percentile scaling (offline). Without dataset, simulate via Monte Carlo on U[0,1]
        X_cal = rng.random((self.mc_samples, 80))
        # avoid zeros in denominator
        denom = np.percentile(np.abs(X_cal), self.percentile, axis=0)
        denom = np.clip(denom, 1e-6, None)
        self.S_diag: np.ndarray = 1.0 / denom  # shape (80,)

        # build structured row family (finite-difference triads with wrap on 80 grid)
        triad_shapes = [
            np.array([-1.0, 0.0, 1.0], dtype=float),  # D
            np.array([-1.0, 1.0, 0.0], dtype=float),  # ramp-left
            np.array([0.0, -1.0, 1.0], dtype=float),  # ramp-right
        ]
        rows: List[np.ndarray] = []
        anchors_per_stride = 10  # compact but diverse
        for s in self.logical_strides:
            for j in range(anchors_per_stride):
                o = (j * (80 // anchors_per_stride)) % 80
                for shape in triad_shapes:
                    r = np.zeros(80, dtype=float)
                    idxs = [((o + t * s) % 80) for t in range(3)]
                    r[idxs[0]] = shape[0]
                    r[idxs[1]] = shape[1]
                    r[idxs[2]] = shape[2]
                    # mean-center and L2-normalize
                    r = r - np.mean(r)
                    nr = np.linalg.norm(r)
                    if nr > 0:
                        r = r / nr
                        rows.append(r)
        if not rows:
            # fallback single row if something went wrong
            e0 = np.zeros(80, dtype=float)
            e0[0] = 1.0
            rows = [e0]
        self._rows: List[np.ndarray] = rows

        # build RM/K-like mask super-bank using Sylvester Walsh-Hadamard of size 128, truncate to 80
        H = self._walsh_hadamard(128)
        masks_full = H  # shape (128,128), entries in {+1,-1}
        masks = masks_full[:, :80].astype(float)

        # greedy screening for Hamming distance diversity
        target_mask_count = 256  # compact, yet diverse
        ham_thr = int(0.35 * 80)
        selected_masks: List[np.ndarray] = []
        for m in masks:
            if not selected_masks:
                selected_masks.append(m.copy())
                if len(selected_masks) >= target_mask_count:
                    break
                continue
            # compute Hamming distance via sign agreement
            agree = [np.sum(np.sign(m) == np.sign(s)) for s in selected_masks]
            min_ham = 80 - max(agree)  # conservative lower bound
            if min_ham >= ham_thr:
                selected_masks.append(m.copy())
                if len(selected_masks) >= target_mask_count:
                    break
        if not selected_masks:
            selected_masks = [np.ones(80, dtype=float)]

        # compose masked row bank; then mutual-coherence screening
        target_bank_size = max(256, 8 * self.n_qubits * self.L)
        composed: List[np.ndarray] = []
        for k in range(target_bank_size * 2):  # oversample before screening
            r = rows[k % len(rows)]
            m = selected_masks[k % len(selected_masks)]
            composed.append((r * m).astype(float))
        bank = self._mutual_coherence_screen(composed, mu=self.mu, target=target_bank_size)
        if len(bank) < target_bank_size // 2:
            # relax criterion if too strict
            bank = self._mutual_coherence_screen(composed, mu=0.40, target=target_bank_size)
        self.bank: np.ndarray = np.stack(bank, axis=0)  # shape (K,80)

        # precompute s_{r,g} via Monte Carlo percentile scaling
        Xc = X_cal * self.S_diag[None, :]  # scaled calibration samples
        self.s_scales: Dict[str, np.ndarray] = {}
        for g in ("pre", "A", "B", "post"):
            qs: List[float] = []
            for v in self.bank:
                dots = Xc @ v  # shape (mc_samples,)
                q = np.percentile(np.abs(dots), self.percentile)
                qs.append(float(max(q, 1e-8)))
            qs_arr = np.array(qs, dtype=float)
            self.s_scales[g] = (self.angle_caps[g] / qs_arr).astype(float)

    # -------------------- helpers --------------------
    @staticmethod
    def _walsh_hadamard(n: int) -> np.ndarray:
        """Sylvester-type Walsh-Hadamard matrix of order n (power of 2)."""
        assert (n & (n - 1)) == 0 and n > 0, "n must be a power of 2"
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        # normalize to +/-1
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
        # small coprime step for ring traversal
        for k in [3, 5, 7, 9, 11, 13]:
            if math.gcd(k, n) == 1:
                return k
        # fallback
        for k in range(2, n):
            if math.gcd(k, n) == 1:
                return k
        return 1

    def _axis_from_pattern(self, pattern: Sequence[str], idx: int) -> str:
        return pattern[idx % len(pattern)]

    def _apply_rot(self, axis: str, angle: float, wire: int) -> None:
        if axis == "X":
            qml.RX(phi=angle, wires=wire)
        elif axis == "Y":
            qml.RY(phi=angle, wires=wire)
        else:
            qml.RZ(phi=angle, wires=wire)

    def _angle(self, l: int, q: int, g: str, x_scaled: np.ndarray) -> float:
        # deterministic index into bank
        # use two small primes to scramble; g_map offsets per gate class
        g_map = {"pre": 0, "A": 1, "B": 2, "post": 3}
        K = self.bank.shape[0]
        idx = (17 * l + 29 * q + 37 * g_map[g]) % K
        v = self.bank[idx]
        dot = float(np.dot(v, x_scaled))
        # layer-wise factor
        if g == "pre":
            c = self.c_pre[l]
        elif g == "A":
            c = self.c_A[l]
        elif g == "B":
            c = self.c_B[l]
        else:
            c = self.c_post[l]
        theta = c * float(self.s_scales[g][idx]) * dot
        # final safety clip to per-class cap
        cap = self.angle_caps[g]
        if theta > cap:
            theta = cap
        elif theta < -cap:
            theta = -cap
        return theta

    def _pairs_for_stride(self, n: int, step: int, offset: int) -> List[Tuple[int, int, int]]:
        # produce unique window triplets (w0, w1, w2) on ring with chord-step traversal
        if n <= 2:
            return []
        step = step % n
        if step == 0:
            step = n // 2 if n % 2 == 0 else max(1, n // 2)
        k = self._coprime_step(n)
        seen_pairs = set()
        triplets: List[Tuple[int, int, int]] = []
        for t in range(n):
            w0 = (offset + t * k) % n
            w1 = (w0 + step) % n
            w2 = (w1 + step) % n
            a, b = min(w0, w1), max(w0, w1)
            c, d = min(w1, w2), max(w1, w2)
            if (a, b) not in seen_pairs:
                seen_pairs.add((a, b))
                # store triplet too to guide ladders
                triplets.append((w0, w1, w2))
            if (c, d) not in seen_pairs:
                seen_pairs.add((c, d))
                # ensure its triplet present; reuse
                if (w0, w1, w2) not in triplets:
                    triplets.append((w0, w1, w2))
        return triplets

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MSMA‑MixEcho‑RMK99.5 (refined) feature map.
        The input x is 80-d PCA features scaled in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 80-dim input by padding/truncation
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < 80:
            x = np.pad(x, (0, 80 - x.size), mode="constant")
        elif x.size > 80:
            x = x[:80]
        # apply fixed diagonal scaling S
        x_scaled = x * self.S_diag

        n = self.n_qubits
        if n <= 0:
            return

        # axis patterns (Gray-like schedule)
        pre_pattern = ["X", "Y", "Z", "Y"]
        post_pattern = ["Y", "Z", "X", "Y"]

        # per-layer build
        for l in range(self.L):
            # Clifford twirl T_l (simple H pattern), then inverse at end (H again)
            for q in range(n):
                if ((q + l) % 2) == 0:
                    qml.H(wires=q)

            # pre single-qubit uploads
            for q in range(n):
                axis = self._axis_from_pattern(pre_pattern, q + l)
                theta = self._angle(l=l, q=q, g="pre", x_scaled=x_scaled)
                self._apply_rot(axis=axis, angle=theta, wire=q)

            # stride steps mapped to device wires
            wire_steps = []
            for s in self.logical_strides:
                sw = s % n
                if sw == 0:
                    sw = n // 2 if n % 2 == 0 else max(1, n // 2)
                if sw not in wire_steps:
                    wire_steps.append(sw)

            # layer alternation: odd l -> A then B, even l -> B then A (1-indexed description)
            # implement in 0-index by checking (l % 2)
            order = ["A", "B"] if ((l % 2) == 0) else ["B", "A"]

            for shell in order:
                for sw in wire_steps:
                    # Echo-A: CZ commutator shell; Echo-B: shifted CNOT ladder
                    if shell == "A":
                        offset = (2 * l + sw) % n
                        triplets = self._pairs_for_stride(n=n, step=sw, offset=offset)
                        # first CZ layer
                        for (w0, w1, w2) in triplets:
                            qml.CZ(wires=[w0, w1])
                            qml.CZ(wires=[w1, w2])
                        # data rotations with checkerboard axes
                        for q in range(n):
                            axis = "X" if ((q + l) % 2 == 0) else "Y"
                            theta = self._angle(l=l, q=q, g="A", x_scaled=x_scaled)
                            self._apply_rot(axis=axis, angle=theta, wire=q)
                        # echo CZ layer
                        for (w0, w1, w2) in triplets:
                            qml.CZ(wires=[w0, w1])
                            qml.CZ(wires=[w1, w2])
                    else:  # shell == "B"
                        offset = (3 * l + sw + 1) % n
                        triplets = self._pairs_for_stride(n=n, step=sw, offset=offset)
                        # first shifted CNOT ladder
                        for (w0, w1, w2) in triplets:
                            qml.CNOT(wires=[w0, w1])
                            qml.CNOT(wires=[w1, w2])
                        # data rotations with complementary checkerboard
                        for q in range(n):
                            axis = "Y" if ((q + l) % 2 == 0) else "X"
                            theta = self._angle(l=l, q=q, g="B", x_scaled=x_scaled)
                            self._apply_rot(axis=axis, angle=theta, wire=q)
                        # echo CNOT ladder
                        for (w0, w1, w2) in triplets:
                            qml.CNOT(wires=[w0, w1])
                            qml.CNOT(wires=[w1, w2])

            # post single-qubit uploads
            for q in range(n):
                axis = self._axis_from_pattern(post_pattern, q + l)
                theta = self._angle(l=l, q=q, g="post", x_scaled=x_scaled)
                self._apply_rot(axis=axis, angle=theta, wire=q)

            # inverse twirl T_l^† (H again)
            for q in range(n):
                if ((q + l) % 2) == 0:
                    qml.H(wires=q)
