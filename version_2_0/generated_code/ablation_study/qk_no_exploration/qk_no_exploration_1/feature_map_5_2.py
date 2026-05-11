import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class QMixCFPB(BaseFeatureMap):
    """QMix-CF-PB (final): Strided Triple-Blend Re-Upload, Sparse Fractal Entangler,
    and Cycling Micro-Bus with Balanced Feature Usage.

    - Device-independent, works for any n_qubits >= 1
    - L layers (default 27)
    - Per-layer rotations: re-upload three axes using triple-stride feature indexing
    - Sparse dyadic IsingZZ entangler
    - Optional cycling GHZ micro-bus phase injection using DCT-II feature rows
    - Optional orthonormal mixers Q_l (fixed, deterministic) applied to x before indexing

    Args:
        n_qubits (int): number of qubits (evaluation target n=10)
        L (int, optional): number of layers. Default: 27
        lambda_strength (float, optional): rotation scale λ for axis re-upload. Default: 0.38
        entangler_strength (float, optional): ZZ entangler angle (radians). Default: 0.9
        use_bus (bool, optional): enable GHZ micro-bus per layer. Default: True
        bus_size (int, optional): bus size b (qubits in GHZ). Default: 3
        bus_strength (float, optional): β for bus RZ(β <v,x>). Default: 0.3 * π
        r_vectors (int, optional): number of DCT rows used for bus feature vectors. Default: 16
        use_mixer (bool, optional): apply fixed orthonormal mixers Q_l to x before indexing. Default: True
        mixer_period (int, optional): number of distinct mixers cycled across layers. Default: 4
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 27,
        lambda_strength: float = 0.38,
        entangler_strength: float = 0.9,
        use_bus: bool = True,
        bus_size: int = 3,
        bus_strength: float = float(0.3 * np.pi),
        r_vectors: int = 16,
        use_mixer: bool = True,
        mixer_period: int = 4,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(L)
        self.lambda_strength: float = float(lambda_strength)
        self.entangler_strength: float = float(entangler_strength)
        self.use_bus: bool = bool(use_bus)
        self.bus_size: int = int(max(1, bus_size))
        self.bus_strength: float = float(bus_strength)
        self.r_vectors: int = int(max(1, r_vectors))
        self.use_mixer: bool = bool(use_mixer)
        self.mixer_period: int = int(max(1, mixer_period))

        # constants
        self.d: int = 80
        self.pi: float = float(np.pi)
        self.kappa_Z: float = float(np.sqrt(2.0))
        self.kappa_X: float = float((1.0 + np.sqrt(5.0)) / 2.0)  # golden ratio
        self.kappa_Y: float = float(np.sqrt(3.0))

        # stride triples (A,B,C) cycling by layer
        self.stride_triples: Tuple[Tuple[int, int, int], ...] = (
            (17, 59, 23),  # A
            (13, 43, 29),  # B
            (11, 7, 31),   # C
        )

        # dyadic offsets for entangler, generated per n_qubits
        self.dyadics: List[int] = self._build_dyadic_offsets(self.n_qubits)

        # precompute DCT-II basis rows (length 80), choose r_vectors evenly spaced frequencies
        self.V: np.ndarray = self._build_dct_rows(self.d, self.r_vectors)

        # fixed orthonormal mixers (deterministic via QR with fixed seed)
        self.Q_list: List[np.ndarray] = self._build_mixers(self.d, self.mixer_period) if self.use_mixer else [np.eye(self.d)]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x is None:
            raise ValueError("Input x must not be None.")
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.d:
            raise ValueError(f"Input x must have shape ({self.d},), got {x.shape}.")

        n = self.n_qubits
        if n <= 0:
            return

        # layers: apply D_l (re-upload) -> optional micro-bus -> entangler
        for l in range(1, self.L + 1):
            # mixer
            y = (self.Q_list[(l - 1) % len(self.Q_list)] @ x) if self.use_mixer else x

            # axis schedules
            cZ = self._axis_scale(self.kappa_Z, l)
            cX = self._axis_scale(self.kappa_X, l)
            cY = self._axis_scale(self.kappa_Y, l)

            # rotation re-upload: per qubit q, in order Y -> X -> Z
            for q in range(n):
                kY = self._k_index(l, axis_idx=3, q=q)  # Y axis index
                kX = self._k_index(l, axis_idx=2, q=q)  # X axis index
                kZ = self._k_index(l, axis_idx=1, q=q)  # Z axis index
                thetaY = cY * float(y[kY])
                thetaX = cX * float(y[kX])
                thetaZ = cZ * float(y[kZ])
                qml.RY(phi=thetaY, wires=q)
                qml.RX(phi=thetaX, wires=q)
                qml.RZ(phi=thetaZ, wires=q)

            # optional micro-bus
            if self.use_bus:
                self._apply_micro_bus(l, x)

            # sparse dyadic IsingZZ entangler
            delta = self.dyadics[(l - 1) % len(self.dyadics)]
            for (u, v) in self._edge_list(n=n, delta=delta):
                qml.IsingZZ(phi=self.entangler_strength, wires=[u, v])

    # ---------------- helpers: indexing & schedules ----------------
    def _get_stride_triple(self, l: int) -> Tuple[int, int, int]:
        return self.stride_triples[(l - 1) % len(self.stride_triples)]

    def _k_index(self, l: int, axis_idx: int, q: int) -> int:
        # k_l(q,axis) = 1 + (S1*(l-1) + S2*(axis-1) + S3*(q)) mod 80, then 0-based
        S1, S2, S3 = self._get_stride_triple(l)
        val = (S1 * (l - 1) + S2 * (axis_idx - 1) + S3 * q) % self.d
        return int(val)

    def _axis_scale(self, kappa: float, l: int) -> float:
        frac = (l * kappa) - np.floor(l * kappa)
        return float(self.lambda_strength * self.pi * frac)

    # ---------------- helpers: entangler ----------------
    def _build_dyadic_offsets(self, n: int) -> List[int]:
        ds: List[int] = []
        d = 1
        while d < max(2, n):
            ds.append(d)
            d *= 2
        if len(ds) == 0:
            ds = [1]
        return ds

    def _edge_list(self, n: int, delta: int) -> List[Tuple[int, int]]:
        edges = set()
        for q in range(n):
            v = (q + delta) % n
            if q == v:
                continue
            u, w = (q, v) if q < v else (v, q)
            edges.add((u, w))
        return sorted(edges)

    # ---------------- helpers: micro-bus (GHZ) ----------------
    def _apply_micro_bus(self, l: int, x: np.ndarray) -> None:
        n = self.n_qubits
        b = min(self.bus_size, n)
        if b <= 0:
            return
        # bus root/wires (deterministic via stride)
        S1, _, _ = self._get_stride_triple(l)
        root = int((S1 * (l - 1)) % n)
        bus = [(root + i) % n for i in range(b)]

        # choose DCT vector index r(l)
        v = self.V[(l - 1) % self.V.shape[0]]
        dot = float(np.dot(v, x))
        phi = float(self.bus_strength * dot)

        # prepare GHZ on 'bus'
        qml.H(wires=bus[0])
        for i in range(1, b):
            qml.CNOT(wires=[bus[i - 1], bus[i]])
        # phase on root
        qml.RZ(phi=phi, wires=bus[0])
        # unprepare GHZ
        for i in range(b - 1, 0, -1):
            qml.CNOT(wires=[bus[i - 1], bus[i]])
        qml.H(wires=bus[0])

    # ---------------- helpers: mixers ----------------
    def _build_mixers(self, d: int, m: int) -> List[np.ndarray]:
        rng = np.random.default_rng(seed=42)
        Qs: List[np.ndarray] = []
        for _ in range(m):
            A = rng.standard_normal((d, d))
            # QR with deterministic sign fix on R diagonal
            Q, R = np.linalg.qr(A)
            s = np.sign(np.diag(R))
            s[s == 0.0] = 1.0
            Q = Q * s
            Qs.append(Q.astype(float))
        return Qs

    # ---------------- helpers: DCT rows ----------------
    def _build_dct_rows(self, N: int, r: int) -> np.ndarray:
        # DCT-II orthonormal rows of length N; select r frequencies s_j = 1 + floor((j-1)*N/r)
        idxs = [1 + (j * N) // r for j in range(r)]
        idxs = [min(N - 1, max(0, k - 1)) for k in idxs]  # convert to 0-based, clamp
        n = np.arange(N, dtype=float)
        V = []
        for k in idxs:
            if k == 0:
                v = np.ones(N, dtype=float) * np.sqrt(1.0 / N)
            else:
                v = np.sqrt(2.0 / N) * np.cos(np.pi * (n + 0.5) * float(k) / float(N))
            # numeric re-normalize
            v = v / np.linalg.norm(v)
            V.append(v)
        return np.vstack(V).astype(float)
