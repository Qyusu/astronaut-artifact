import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml


class TriAxisEPEv12RobustQuantEq(BaseFeatureMap):
    """TriAxis‑EPE v12‑RobustQuantEq‑LinearEmbed+Guarantees feature map.

    Deterministic, Q‑portable feature map with:
    - Hybrid minimal linear embeddings (sparse one‑hot + DCT rows) per axis
    - Tri‑axial single‑qubit rotations
    - Echoed palindromic ZZ entanglers scheduled via Cayley/round‑robin pairings
    - Robust per‑row analytic normalization with shrinkage
    - Continuous entangler echo strength alpha_t from overlap proxy

    Args:
        n_qubits (int): number of qubits
        reps (int, optional): number of epochs over the T_epoch schedule. Defaults to 2.
        wrap_shift (int, optional): time‑multiplex shift in feature→sublayer map. Defaults to 3.
        gap_stride (int, optional): stride for cycling through perfect matchings. Defaults to 3.
        gap_offset (int, optional): offset for matching index cycle. Defaults to 1.
        base_single_scale (float, optional): global scale for singles. Defaults to 0.9.
        axis_scales (Tuple[float,float,float], optional): per‑axis multipliers (X,Y,Z). Defaults to (1.0, 0.9, 0.7).
        beta (float, optional): exponent on axis frequencies. Defaults to 1.0.
        theta_zz_scale (float, optional): global ZZ strength (Theta_ZZ). Defaults to 0.65.
        lambda_shrink (float, optional): shrinkage toward reference for ZZ/RMS. Defaults to 0.2.
        c_epsilon (float, optional): lower bound factor for per‑row scales. Defaults to 0.25.
        alpha_min (float, optional): minimum echo strength. Defaults to 0.12.
        alpha_max (float, optional): maximum echo strength. Defaults to 0.85.
        clip_angle (float, optional): absolute clip for any angle. Defaults to np.pi.
        safety_zz (float, optional): hard cap for |ZZ angle| per half echo. Defaults to np.pi/3.
        dct_bias (int, optional): small axis‑dependent offset for DCT row indexing. Defaults to 7.
        seed_perm (int, optional): seed for deterministic permutations. Defaults to 13.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int = 2,
        wrap_shift: int = 3,
        gap_stride: int = 3,
        gap_offset: int = 1,
        base_single_scale: float = 0.9,
        axis_scales: Tuple[float, float, float] = (1.0, 0.9, 0.7),
        beta: float = 1.0,
        theta_zz_scale: float = 0.65,
        lambda_shrink: float = 0.2,
        c_epsilon: float = 0.25,
        alpha_min: float = 0.12,
        alpha_max: float = 0.85,
        clip_angle: float = np.pi,
        safety_zz: float = np.pi / 3.0,
        dct_bias: int = 7,
        seed_perm: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.reps: int = max(1, int(reps))
        self.wrap_shift: int = int(wrap_shift)
        self.gap_stride: int = max(1, int(gap_stride))
        self.gap_offset: int = int(gap_offset)

        self.base_single_scale: float = float(base_single_scale)
        self.axis_scales: Tuple[float, float, float] = tuple(axis_scales)
        self.beta: float = float(beta)

        self.theta_zz_scale: float = float(theta_zz_scale)
        self.lambda_shrink: float = float(lambda_shrink)
        self.c_epsilon: float = float(c_epsilon)
        self.alpha_min: float = float(alpha_min)
        self.alpha_max: float = float(alpha_max)
        self.clip_angle: float = float(clip_angle)
        self.safety_zz: float = float(safety_zz)
        self.dct_bias: int = int(dct_bias)
        self.seed_perm: int = int(seed_perm)

        # deterministic rational frequency surrogates (sqrt2, phi, sqrt3)
        self.freq_axis: Tuple[float, float, float] = (
            239.0 / 169.0,  # X
            987.0 / 610.0,  # Y
            577.0 / 333.0,  # Z
        )

    # ---------------------- utilities ----------------------
    def _round_robin_matchings(self, Q: int) -> List[List[Tuple[int, int]]]:
        if Q < 2:
            return []
        dummy = -1
        odd = (Q % 2 == 1)
        nodes = list(range(Q))
        if odd:
            nodes.append(dummy)
        N = len(nodes)
        rounds = N - 1
        matchings: List[List[Tuple[int, int]]] = []
        arr = nodes[:]
        for _ in range(rounds):
            pairs: List[Tuple[int, int]] = []
            for i in range(N // 2):
                a = arr[i]
                b = arr[N - 1 - i]
                if a != dummy and b != dummy:
                    pairs.append((a, b))
            matchings.append(pairs)
            arr = [arr[0]] + [arr[-1]] + arr[1:-1]
        return matchings

    def _permute(self, n: int, axis_id: int) -> np.ndarray:
        # simple LCG-based permutation, deterministic by axis and seed
        a = 1103515245 + 12345 * (axis_id + 1)
        c = 12345 + 1103515245 * (self.seed_perm + axis_id)
        mod = 2 ** 31 - 1
        idx = np.arange(n, dtype=np.int64)
        key = (a * (idx + 1) + c) % mod
        order = np.argsort(key, kind="mergesort")
        return order.astype(int)

    def _dct_row(self, n: int, k: int) -> np.ndarray:
        # Orthonormal DCT-II row
        j = np.arange(n, dtype=float)
        vec = np.cos(np.pi / n * (j + 0.5) * float(k))
        if k == 0:
            vec *= np.sqrt(1.0 / n)
        else:
            vec *= np.sqrt(2.0 / n)
        return vec

    def _schedule(self, n_feat: int, Q: int, T_epoch: int) -> List[List[Optional[int]]]:
        sch: List[List[Optional[int]]] = [[None for _ in range(Q)] for _ in range(T_epoch)]
        for i in range(n_feat):
            q = i % Q
            c = i // Q
            t = (c + self.wrap_shift * q) % T_epoch
            sch[t][q] = i
        return sch

    def _row_and_value(self, x_c: np.ndarray, idx: Optional[int], n_feat: int, axis_id: int, t: int, q: int) -> Tuple[np.ndarray, float]:
        # hybrid row: 50% one-hot (permuted), 50% DCT
        w_s, w_d = 0.5, 0.5
        row = np.zeros(n_feat, dtype=float)
        if idx is not None:
            perm = self._permute(n_feat, axis_id=axis_id)
            j = int(perm[idx])
            row[j] += w_s
        # DCT row index deterministic
        k = (t * self.n_qubits + q + (axis_id + 1) * self.dct_bias) % n_feat
        row += w_d * self._dct_row(n_feat, k)
        y = float(row @ x_c)
        return row, y

    def _row_scale(self, row: np.ndarray, x_c: np.ndarray) -> float:
        # analytic conservative scale: z_0.99 * ||row||_2 * std(x)
        z = 2.33
        std_x = float(np.sqrt(np.mean(x_c * x_c)) + 1e-12)
        eps = self.c_epsilon * std_x
        scale = max(z * float(np.linalg.norm(row, ord=2)) * std_x, eps, 1e-9)
        return scale

    def _alpha_sequence(self, matchings: List[List[Tuple[int, int]]], T_total: int) -> List[float]:
        if len(matchings) == 0:
            return [self.alpha_min for _ in range(T_total)]
        # build proxies for all sublayers given deterministic matching selection
        nM = len(matchings)
        proxies: List[float] = []
        prev_used: Optional[set] = None
        for t in range(T_total):
            m_idx = (t * self.gap_stride + self.gap_offset) % nM
            Mt = matchings[m_idx]
            used = set([a for p in Mt for a in p])
            if prev_used is None:
                overlap = 0
            else:
                overlap = len(used.intersection(prev_used))
            proxy = overlap / max(1, self.n_qubits)
            proxies.append(proxy)
            prev_used = used
        p_min = float(np.min(proxies))
        p_max = float(np.max(proxies))
        alphas: List[float] = []
        for p in proxies:
            if p_max - p_min < 1e-12:
                z = 0.0
            else:
                z = (p - p_min) / (p_max - p_min)
            a = self.alpha_min + (self.alpha_max - self.alpha_min) * np.clip(z, 0.0, 1.0)
            alphas.append(float(a))
        return alphas

    # ---------------------- feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        n_feat = int(x.shape[0])
        T_epoch = int(np.ceil(n_feat / max(1, Q)))
        T_total = T_epoch * self.reps

        # schedule and matchings
        schedule = self._schedule(n_feat=n_feat, Q=Q, T_epoch=T_epoch)
        matchings = self._round_robin_matchings(Q)
        nM = max(1, len(matchings))
        alphas = self._alpha_sequence(matchings=matchings, T_total=T_total)

        # centered features for stability
        x_c = x.astype(float) - 0.5

        # axis frequency-scaled gains
        freqX, freqY, freqZ = self.freq_axis
        axX, axY, axZ = self.axis_scales
        gX = (freqX ** self.beta) * axX * self.base_single_scale
        gY = (freqY ** self.beta) * axY * self.base_single_scale
        gZ = (freqZ ** self.beta) * axZ * self.base_single_scale

        prev_M: Optional[List[Tuple[int, int]]] = None
        t_global = 0
        for rep in range(self.reps):
            for t_ep in range(T_epoch):
                # per-qubit rows and values per axis
                thetaX = np.zeros(Q, dtype=float)
                thetaY = np.zeros(Q, dtype=float)
                thetaZ = np.zeros(Q, dtype=float)

                # also collect Y-axis raw y for ZZ
                yY_raw = np.zeros(Q, dtype=float)

                for q in range(Q):
                    idx = schedule[t_ep][q]
                    # X-axis
                    rowX, yX = self._row_and_value(x_c=x_c, idx=idx, n_feat=n_feat, axis_id=0, t=t_global, q=q)
                    sX = yX / self._row_scale(row=rowX, x_c=x_c)
                    # Y-axis
                    rowY, yY = self._row_and_value(x_c=x_c, idx=idx, n_feat=n_feat, axis_id=1, t=t_global, q=q)
                    sY = yY / self._row_scale(row=rowY, x_c=x_c)
                    # Z-axis
                    rowZ, yZ = self._row_and_value(x_c=x_c, idx=idx, n_feat=n_feat, axis_id=2, t=t_global, q=q)
                    sZ = yZ / self._row_scale(row=rowZ, x_c=x_c)

                    # deterministic sign masks
                    def sgn(axis_id: int) -> float:
                        key = (self.seed_perm * 1315423911) ^ (axis_id * 97531 + (t_global + 1) * 104729 + (q + 7) * 31337)
                        return 1.0 if ((key & 1) == 0) else -1.0

                    thetaX[q] = float(np.clip(sgn(0) * gX * sX, -self.clip_angle, self.clip_angle))
                    thetaY[q] = float(np.clip(sgn(1) * gY * sY, -self.clip_angle, self.clip_angle))
                    thetaZ[q] = float(np.clip(sgn(2) * gZ * sZ, -self.clip_angle, self.clip_angle))
                    yY_raw[q] = yY  # unscaled Y-axis projection for ZZ normalization

                # choose matching and alpha_t
                m_idx = (t_global * self.gap_stride + self.gap_offset) % nM
                M_t = matchings[m_idx]
                alpha_t = alphas[t_global]

                # ZZ normalization with shrinkage
                if len(M_t) > 0:
                    sums = [yY_raw[q] + yY_raw[r] for (q, r) in M_t]
                    rms = float(np.sqrt(np.mean(np.square(sums))) + 1e-12)
                else:
                    rms = 1.0
                sigma_shrunk = (1.0 - self.lambda_shrink) * rms + self.lambda_shrink * 0.5
                sigma_shrunk = max(sigma_shrunk, 1e-6)

                # 1) Forward tri-axis singles
                for q in range(Q):
                    qml.RX(phi=thetaX[q], wires=q)
                    qml.RY(phi=thetaY[q], wires=q)
                    qml.RZ(phi=thetaZ[q], wires=q)

                # helper for ZZ base
                def zz_base_angle(q: int, r: int) -> float:
                    base = self.theta_zz_scale * (yY_raw[q] + yY_raw[r]) / sigma_shrunk
                    base = float(np.clip(base, -self.clip_angle, self.clip_angle))
                    # safety cap per half echo
                    base = float(np.sign(base) * min(abs(base), self.safety_zz))
                    return base

                # 2) First entangler half (echoed)
                for (q, r) in M_t:
                    phi_half = 0.5 * alpha_t * zz_base_angle(q, r)
                    if abs(phi_half) > 1e-12:
                        qml.IsingZZ(phi=phi_half, wires=[q, r])

                # 3) Inverse singles (palindrome)
                for q in range(Q):
                    qml.RZ(phi=-thetaZ[q], wires=q)
                    qml.RY(phi=-thetaY[q], wires=q)
                    qml.RX(phi=-thetaX[q], wires=q)

                # 4) Second entangler half (echoed)
                for (q, r) in M_t:
                    phi_half = 0.5 * alpha_t * zz_base_angle(q, r)
                    if abs(phi_half) > 1e-12:
                        qml.IsingZZ(phi=phi_half, wires=[q, r])

                prev_M = M_t
                t_global += 1
