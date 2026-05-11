import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class RR6XYRZQ95v3FeatureMap(BaseFeatureMap):
    """RR6-XYRZ-Q95-v3: Data-aware orthogonal banks (deterministic),
    prime-step mapper, and XY echo sequence with RZ interleaves.

    Design highlights (deterministic, non-trainable):
    - Banks A/B/C: A is orthonormal DCT; B,C are Householder-reflected variants (fixed seed).
    - Prime-step template mapper: chooses stride/offset from candidate set to minimize
      pair-occurrence imbalance across layers (label-free, deterministic).
    - Encoding: linear angles from bank rows; singles via RZ; pairs via palindromic XY echo
      (three segments) with optional asymmetry delta and RZ interleaves (XYRZ).
    - Works for any number of qubits n and feature dimension D (= len(x)). Defaults tuned for n=10.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): number of layers. Defaults to 6.
        use_mixers (bool, optional): enable fixed RX/RY mixers. Defaults to True.
        mixer_rx (float, optional): RX angle (radians). Defaults to np.pi/8.
        mixer_ry (float, optional): RY angle (radians). Defaults to np.pi/16.
        periodic_H (bool, optional): insert H^n at start of even layers. Defaults to False.
        delta (float, optional): asymmetry for XY echo weights. Defaults to 0.10.
        s_phi (Optional[float], optional): scale for singles (RZ). If None, set to 0.60/sqrt(D). Defaults to None.
        s_xy (Optional[float], optional): scale for XY entanglers. If None, set to 0.90/sqrt(D). Defaults to None.
        s_z_echo (Optional[float], optional): scale for interleaved RZ echos in pair blocks. If None, 0.35/sqrt(D). Defaults to None.
        angle_clip (float, optional): symmetric clip for all computed angles (radians). Defaults to 0.45.
        seed (int, optional): deterministic seed for bank reflections and tie-breakers. Defaults to 20250701.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 6,
        use_mixers: bool = True,
        mixer_rx: float = float(np.pi / 8.0),
        mixer_ry: float = float(np.pi / 16.0),
        periodic_H: bool = False,
        delta: float = 0.10,
        s_phi: Optional[float] = None,
        s_xy: Optional[float] = None,
        s_z_echo: Optional[float] = None,
        angle_clip: float = 0.45,
        seed: int = 20250701,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.use_mixers: bool = bool(use_mixers)
        self.mixer_rx: float = float(mixer_rx)
        self.mixer_ry: float = float(mixer_ry)
        self.periodic_H: bool = bool(periodic_H)
        self.delta: float = float(np.clip(delta, 0.0, 0.5))
        self.s_phi_user: Optional[float] = s_phi
        self.s_xy_user: Optional[float] = s_xy
        self.s_z_echo_user: Optional[float] = s_z_echo
        self.angle_clip: float = float(max(0.0, angle_clip))
        self.seed: int = int(seed)

        # internal state (lazy init when D known)
        self.D: Optional[int] = None
        self._A: Optional[np.ndarray] = None  # (D, D)
        self._B: Optional[np.ndarray] = None  # (D, D)
        self._C: Optional[np.ndarray] = None  # (D, D)
        self._rng = np.random.default_rng(self.seed)

        # chosen mapper params and precomputed tables
        self._stride: Optional[int] = None
        self._offset: Optional[int] = None
        self._t_cache: Optional[np.ndarray] = None  # (L, n) template indices

        # round-robin pairings per layer
        self._pairs: Optional[List[List[Tuple[int, int]]]] = None

        # resolved scales after D known
        self._s_phi: Optional[float] = None
        self._s_xy: Optional[float] = None
        self._s_z_echo: Optional[float] = None

    # -------------------- helpers: banks and mapping --------------------
    def _build_dct(self, D: int) -> np.ndarray:
        # Orthonormal DCT-II basis as rows
        k = np.arange(D, dtype=float)[:, None]
        n = np.arange(D, dtype=float)[None, :]
        base = np.cos(np.pi / D * (n + 0.5) * k)
        base[0, :] = base[0, :] * (1.0 / np.sqrt(D))
        if D > 1:
            base[1:, :] = base[1:, :] * np.sqrt(2.0 / D)
        return base

    def _householder(self, u: np.ndarray) -> np.ndarray:
        u = u.astype(float)
        u = u / (np.linalg.norm(u) + 1e-12)
        H = np.eye(u.size) - 2.0 * np.outer(u, u)
        return H

    def _build_banks(self, D: int) -> None:
        # A: DCT; B,C: Householder-reflected A with deterministic u's
        A = self._build_dct(D)
        # deterministic unit vectors from fixed RNG
        uB = self._rng.normal(size=D)
        uC = self._rng.normal(size=D)
        HB = self._householder(uB)
        HC = self._householder(uC)
        B = HB @ A
        C = HC @ A
        # row-normalize (should already be orthonormal, keep numerical stability)
        for M in (A, B, C):
            rn = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
            M /= rn
        self._A, self._B, self._C = A, B, C

    def _round_robin_pairs(self, n: int) -> List[List[Tuple[int, int]]]:
        # Standard circle method producing n-1 rounds for even n; reuse by modulo for more layers
        arr = list(range(n))
        rounds: List[List[Tuple[int, int]]] = []
        R = n - 1 if n > 1 else 1
        for _ in range(R):
            pairs = []
            for i in range(n // 2):
                a = arr[i]
                b = arr[-(i + 1)]
                if a != b:
                    pairs.append((a, b))
            rounds.append(pairs)
            if n <= 2:
                continue
            # rotate keeping first fixed
            arr = [arr[0]] + [arr[-1]] + arr[1:-1]
        return rounds

    def _choose_stride_offset(self, D: int, pairs: List[List[Tuple[int, int]]]) -> Tuple[int, int]:
        # Evaluate imbalance metric over candidates; pick min (tie-break: smallest stride, then offset)
        s_cands = [3, 7, 11, 13, 17, 19]
        o_cands = [0, 7, 13]
        best = (s_cands[0], o_cands[1])
        best_I = np.inf
        L = self.n_layers
        n = self.n_qubits
        for s in s_cands:
            for o in o_cands:
                counts = np.zeros(D, dtype=float)
                for l in range(L):
                    layer_pairs = pairs[l % len(pairs)]
                    for (i, j) in layer_pairs:
                        ti = (l * n + s * i + o) % D
                        tj = (l * n + s * j + o) % D
                        counts[ti] += 1.0
                        counts[tj] += 1.0
                mu = counts.mean()
                sd = counts.std() + 1e-12
                I = np.max(np.abs(counts - mu)) / sd
                if I < best_I - 1e-12 or (np.isclose(I, best_I) and (s < best[0] or (s == best[0] and o < best[1]))):
                    best_I = I
                    best = (s, o)
        return best

    def _ensure_setup(self, D: int) -> None:
        if self.D == D and self._pairs is not None:
            return
        self.D = D
        self._build_banks(D)
        self._pairs = self._round_robin_pairs(self.n_qubits)
        self._stride, self._offset = self._choose_stride_offset(D, self._pairs)
        # precompute template indices t(l,q)
        L, n = self.n_layers, self.n_qubits
        tcache = np.zeros((L, n), dtype=int)
        for l in range(L):
            for q in range(n):
                tcache[l, q] = (l * n + self._stride * q + self._offset) % D
        self._t_cache = tcache
        # resolve scales
        self._s_phi = self.s_phi_user if self.s_phi_user is not None else float(0.60 / np.sqrt(float(D)))
        self._s_xy = self.s_xy_user if self.s_xy_user is not None else float(0.90 / np.sqrt(float(D)))
        self._s_z_echo = self.s_z_echo_user if self.s_z_echo_user is not None else float(0.35 / np.sqrt(float(D)))

    def _clip(self, val: float) -> float:
        return float(np.clip(val, -self.angle_clip, self.angle_clip))

    # -------------------- circuit blocks --------------------
    def _apply_singles(self, l: int, x: np.ndarray) -> None:
        # RZ(phi_q) with phi_q = s_phi * <A_{tau}, x>
        assert self._A is not None and self._t_cache is not None and self._s_phi is not None
        for q in range(self.n_qubits):
            tau = self._t_cache[l, q]
            v = self._A[tau]
            phi = self._s_phi * float(np.dot(v, x))
            phi = self._clip(phi)
            qml.RZ(phi=phi, wires=q)

    def _apply_pair_block(self, l: int, x: np.ndarray) -> None:
        # Palindromic XY echo with RZ interleaves (XYRZ-echo)
        assert self._B is not None and self._C is not None and self._t_cache is not None
        assert self._s_xy is not None and self._s_z_echo is not None and self._pairs is not None
        # three-segment weights with asymmetry delta
        d = self.delta
        w1 = (1.0 + d) / 3.0
        w2 = (1.0 - 2.0 * d) / 3.0
        w3 = (1.0 + d) / 3.0
        layer_pairs = self._pairs[l % len(self._pairs)]
        for (i, j) in layer_pairs:
            ti = self._t_cache[l, i]
            tj = self._t_cache[l, j]
            bi = self._B[ti]
            bj = self._B[tj]
            # signed combination promotes anti/correlation content deterministically
            sgn = -1.0 if ((i + j + l) % 2 == 1) else 1.0
            gamma = self._s_xy * (float(np.dot(bi, x)) + sgn * float(np.dot(bj, x))) / np.sqrt(2.0)
            gamma = self._clip(gamma)
            # interleaved RZ echo angles from C-bank
            ci = self._C[ti]
            cj = self._C[tj]
            z_i = self._clip(self._s_z_echo * float(np.dot(ci, x)))
            z_j = self._clip(self._s_z_echo * float(np.dot(cj, x)))
            # apply XY palindromic segments with RZ interleaves
            if gamma != 0.0:
                qml.IsingXY(phi=2.0 * w1 * gamma, wires=[i, j])
            if z_i != 0.0:
                qml.RZ(phi=z_i, wires=i)
            if z_j != 0.0:
                qml.RZ(phi=-z_j, wires=j)
            if gamma != 0.0:
                qml.IsingXY(phi=2.0 * w2 * gamma, wires=[i, j])
            if z_i != 0.0:
                qml.RZ(phi=-z_i, wires=i)
            if z_j != 0.0:
                qml.RZ(phi=z_j, wires=j)
            if gamma != 0.0:
                qml.IsingXY(phi=2.0 * w3 * gamma, wires=[i, j])

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        D = int(x.shape[0])
        self._ensure_setup(D)

        # initial state: H^n
        for q in range(self.n_qubits):
            qml.H(wires=q)

        for l in range(self.n_layers):
            if self.periodic_H and (l % 2 == 0):
                for q in range(self.n_qubits):
                    qml.H(wires=q)

            if self.use_mixers:
                for q in range(self.n_qubits):
                    qml.RX(phi=self.mixer_rx, wires=q)
                    qml.RY(phi=self.mixer_ry, wires=q)

            # Singles (RZ encodings from A-bank)
            self._apply_singles(l, x)

            # Pair XY echo blocks (from B- and C-banks)
            self._apply_pair_block(l, x)

            if self.use_mixers:
                for q in range(self.n_qubits):
                    qml.RY(phi=self.mixer_ry, wires=q)
                    qml.RX(phi=self.mixer_rx, wires=q)

            if self.periodic_H and (l % 2 == 1):
                for q in range(self.n_qubits):
                    qml.H(wires=q)
