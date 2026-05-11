import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Optional, Sequence, Tuple, List


class OMFAEpZZv2FeatureMap(BaseFeatureMap):
    """OMFAE-pZZ v2: Nested-Validated OMFAE with Exact DCT-II, Deterministic Mapping,
    Robust Normalization and Adaptation Modes.

    Core: y = C x (orthonormal DCT-II), deterministic coprime-permutation index mapping,
    prime-scaled rotations and asymmetric ZZ entanglers with robust, clipped normalization.

    Defaults target 10-qubit noiseless simulation but work for any qubit count.

    Args:
        n_qubits (int): number of qubits
        frequencies (Sequence[int], optional): frequency multipliers f in angles. Default (1,3,5,7).
        theta_x_star (float, optional): base target angle for RX channel. Default pi/2.
        theta_z_star (float, optional): base target angle for RZ channel. Default pi/2.
        theta_zz_star (float, optional): base target angle for ZZ channel. Default pi/4.
        lambda_min (float, optional): min clip for single-qubit scalers. Default 1e-4.
        lambda_max (float, optional): max clip for single-qubit scalers. Default pi/2.
        gamma_min (float, optional): min clip for ZZ scalers. Default 1e-5.
        gamma_max (float, optional): max clip for ZZ scalers. Default pi/2.
        reuse_step (Optional[int], optional): coprime step r for permutation; default 7 (auto-adjusted if not coprime).
        weighting_mode (str, optional): 'arith' (default) or 'geom' for ZZ alpha/beta weights.
        normalizer_mode (str, optional): 'p99' (default), 'mad', 'winsor', or 'auto' (uses p99 if others unset).
        stabilizer_cp_phi (Optional[float], optional): fixed Controlled-Phase stabilizer angle; if None use ZZ embedding.
        repeats (int, optional): macro-layer repeats to increase depth beyond coverage. Default 1.
    """

    def __init__(
        self,
        n_qubits: int,
        frequencies: Optional[Sequence[int]] = None,
        theta_x_star: float = math.pi / 2.0,
        theta_z_star: float = math.pi / 2.0,
        theta_zz_star: float = math.pi / 4.0,
        lambda_min: float = 1e-4,
        lambda_max: float = math.pi / 2.0,
        gamma_min: float = 1e-5,
        gamma_max: float = math.pi / 2.0,
        reuse_step: Optional[int] = 7,
        weighting_mode: str = "arith",
        normalizer_mode: str = "p99",
        stabilizer_cp_phi: Optional[float] = None,
        repeats: int = 1,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.D: int = 80

        # Hyperparameters
        self.frequencies: Tuple[int, ...] = tuple(frequencies) if frequencies is not None else (1, 3, 5, 7)
        self.theta_x_star: float = float(theta_x_star)
        self.theta_z_star: float = float(theta_z_star)
        self.theta_zz_star: float = float(theta_zz_star)
        self.lambda_min: float = float(lambda_min)
        self.lambda_max: float = float(lambda_max)
        self.gamma_min: float = float(gamma_min)
        self.gamma_max: float = float(gamma_max)
        self.weighting_mode: str = str(weighting_mode)
        self.normalizer_mode: str = str(normalizer_mode)
        self.stabilizer_cp_phi: Optional[float] = stabilizer_cp_phi if stabilizer_cp_phi is None else float(stabilizer_cp_phi)
        self.repeats: int = int(max(1, repeats))

        # DCT-II orthonormal basis
        self.C: np.ndarray = self._orthonormal_dct(self.D)

        # Deterministic permutation from band-interleaving + coprime step
        self.reuse_step: int = self._coprime_step(self.D, 7 if reuse_step is None else int(reuse_step))
        self.perm: np.ndarray = self._build_permutation(self.D, self.reuse_step)

        # Default statistics (can be replaced via set_statistics)
        self._p99: np.ndarray = np.ones(self.D, dtype=float)
        self._mad: Optional[np.ndarray] = None
        self._winsor: Optional[np.ndarray] = None

        # Select normalizer and precompute depth and pair generator
        self.s_norm: np.ndarray = self._select_normalizer()
        self.depth_L: int = int(math.ceil(self.D / (2 * max(1, self.n_qubits) * max(1, len(self.frequencies))))) * self.repeats
        self.gen_step: int = self._pair_generator(self.n_qubits)

        # Fixed sign sequence (+1,+1,-1,+1,-1,-1,+1,-1,...) repeated (for potential residual mixes)
        base_sign = [1, 1, -1, 1, -1, -1, 1, -1]
        self.sign_seq: np.ndarray = np.array([base_sign[i % len(base_sign)] for i in range(self.D)], dtype=float)

    def set_statistics(
        self,
        p99_y: Optional[np.ndarray] = None,
        mad_y: Optional[np.ndarray] = None,
        winsor_y: Optional[np.ndarray] = None,
    ) -> None:
        """Set per-feature statistics computed on training folds; recomputes normalizer and scalers.

        Args:
            p99_y (np.ndarray, optional): shape (D,), 99th percentile of |(C x)_i|.
            mad_y (np.ndarray, optional): shape (D,), MAD-based scales (1.4826*MAD).
            winsor_y (np.ndarray, optional): shape (D,), winsorized-p95 std proxies.
        """
        if p99_y is not None:
            arr = np.asarray(p99_y, dtype=float).reshape(self.D)
            self._p99 = np.maximum(arr, 1e-12)
        if mad_y is not None:
            self._mad = np.maximum(np.asarray(mad_y, dtype=float).reshape(self.D), 1e-12)
        if winsor_y is not None:
            self._winsor = np.maximum(np.asarray(winsor_y, dtype=float).reshape(self.D), 1e-12)
        self.s_norm = self._select_normalizer()

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the OMFAE-pZZ v2 circuit (no measurements).

        Args:
            x (np.ndarray): input data shape (80,).
        """
        x = np.asarray(x, dtype=float).reshape(self.D)
        y = self.C @ x  # DCT-II projection

        Q = self.n_qubits
        wires = list(range(Q))
        idx_global = 0

        for L in range(self.depth_L):
            for f in self.frequencies:
                # Record indices used by each qubit for this sublayer
                idx_i: List[int] = [0] * Q
                idx_j: List[int] = [0] * Q

                # Single-qubit embeddings
                for q in wires:
                    i = int(self.perm[idx_global % self.D])
                    idx_global += 1
                    j = int(self.perm[idx_global % self.D])
                    idx_global += 1
                    idx_i[q] = i
                    idx_j[q] = j

                    lam_x = self._clip(self.theta_x_star / (float(f) * self.s_norm[i]), self.lambda_min, self.lambda_max)
                    lam_z = self._clip(self.theta_z_star / (float(f) * self.s_norm[j]), self.lambda_min, self.lambda_max)

                    theta_x = float(f) * lam_x * y[i]
                    theta_z = float(f) * lam_z * y[j]

                    qml.RZ(phi=theta_z, wires=q)
                    qml.RX(phi=theta_x, wires=q)

                # Pairing: Cayley step (generator coprime with Q), unique pairs only
                if self.stabilizer_cp_phi is not None:
                    used = set()
                    for q in wires:
                        r = (q + self.gen_step) % Q
                        a, b = (q, r) if q < r else (r, q)
                        if a == b or (a, b) in used:
                            continue
                        used.add((a, b))
                        qml.ControlledPhaseShift(phi=self.stabilizer_cp_phi, wires=[a, b])
                else:
                    used = set()
                    for q in wires:
                        r = (q + self.gen_step) % Q
                        a, b = (q, r) if q < r else (r, q)
                        if a == b or (a, b) in used:
                            continue
                        used.add((a, b))

                        i_a = idx_i[a]
                        j_b = idx_j[b]
                        s_i = self.s_norm[i_a]
                        s_j = self.s_norm[j_b]

                        if self.weighting_mode == "geom":
                            wi = math.sqrt(s_j)
                            wj = math.sqrt(s_i)
                        else:
                            wi = s_j
                            wj = s_i
                        denom = wi + wj + 1e-8
                        alpha = self._clip(wi / denom, 0.05, 0.95)
                        beta = self._clip(wj / denom, 0.05, 0.95)

                        gamma = self._clip(self.theta_zz_star / (float(f) * max(s_i, s_j)), self.gamma_min, self.gamma_max)
                        theta_zz = float(f) * gamma * (alpha * y[i_a] + beta * y[j_b])

                        qml.IsingZZ(phi=theta_zz, wires=[a, b])

    # ----------------- helpers -----------------
    def _orthonormal_dct(self, N: int) -> np.ndarray:
        C = np.zeros((N, N), dtype=float)
        factor = math.pi / float(N)
        s0 = math.sqrt(1.0 / float(N))
        s = math.sqrt(2.0 / float(N))
        for k in range(N):
            sk = s0 if k == 0 else s
            for n in range(N):
                C[k, n] = sk * math.cos((n + 0.5) * k * factor)
        return C

    def _band_indices(self, D: int) -> Tuple[List[int], List[int], List[int]]:
        # Match 80-> (27,27,26) proportionally for general D
        h_len = int(round(D * 27 / 80))
        m_len = int(round(D * 27 / 80))
        if h_len + m_len > D - 1:
            m_len = max(1, D - h_len - 1)
        l_len = D - (h_len + m_len)
        high = list(range(0, h_len))
        mid = list(range(h_len, h_len + m_len))
        low = list(range(h_len + m_len, D))
        return high, low, mid  # interleave order High, Low, Mid

    def _build_permutation(self, D: int, r: int) -> np.ndarray:
        high, low, mid = self._band_indices(D)
        buckets = [high, low, mid]
        curs = [0, 0, 0]
        base_seq: List[int] = []
        while len(base_seq) < D:
            for b in range(3):
                if curs[b] < len(buckets[b]):
                    base_seq.append(buckets[b][curs[b]])
                    curs[b] += 1
                if len(base_seq) >= D:
                    break
        perm = np.zeros(D, dtype=int)
        for k in range(D):
            perm[k] = base_seq[(k * r) % D]
        return perm

    def _coprime_step(self, D: int, r: int) -> int:
        r = max(1, int(r))
        if math.gcd(r, D) == 1:
            return r
        for cand in [3, 5, 7, 9, 11, 13, 17, 19, 23, 29, 31]:
            if math.gcd(cand, D) == 1:
                return cand
        return 1

    def _pair_generator(self, Q: int) -> int:
        if Q <= 1:
            return 1
        for g in [3, 5, 7, 9, 11, 13, 17, 19, 23, 29]:
            if math.gcd(g, Q) == 1:
                return g % Q if (g % Q) != 0 else 1
        return 1

    def _select_normalizer(self) -> np.ndarray:
        mode = self.normalizer_mode.lower()
        p99 = np.maximum(self._p99, 1e-12)
        if mode == "p99":
            return p99
        if mode == "mad" and self._mad is not None:
            return np.maximum(self._mad, 1e-12)
        if mode == "winsor" and self._winsor is not None:
            return np.maximum(self._winsor, 1e-12)
        # auto: prefer p99; fallback to first available
        if mode == "auto":
            if self._p99 is not None:
                return p99
            if self._mad is not None:
                return np.maximum(self._mad, 1e-12)
            if self._winsor is not None:
                return np.maximum(self._winsor, 1e-12)
        return p99

    def _clip(self, v: float, vmin: float, vmax: float) -> float:
        if v < vmin:
            return vmin
        if v > vmax:
            return vmax
        return v
