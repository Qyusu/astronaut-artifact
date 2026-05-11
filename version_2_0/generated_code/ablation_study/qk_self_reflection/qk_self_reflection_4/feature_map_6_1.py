import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict


class CWHIPZYZXYThetaPostRZV2FeatureMap(BaseFeatureMap):
    """C-WHIP-ZYZ-XYθ+PostRZ (refined v2) feature map.

    Linear, non-trainable feature map with axis-specific chirps, multi-basis channels,
    XY ring entanglers with data-dependent azimuth and small angle modulation, edge ZZ phases,
    and post-entangler RZ re-injection. Qubit-count agnostic.
    """

    def __init__(self, n_qubits: int, sensitivity_mode: str = "conservative", enable_skip_xy: bool = False, seed: int = 777) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            sensitivity_mode (str, optional): 'conservative' (default) or 'enhanced' for delta-theta scale.
            enable_skip_xy (bool, optional): enable optional long-range skip XY entanglers. Defaults to False.
            seed (int, optional): deterministic seed controlling fixed bases and chirps. Defaults to 777.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self._seed: int = int(seed)
        self.enable_skip_xy: bool = bool(enable_skip_xy)

        # Base entangler angle and optional skip entangler angle
        self.theta0: float = float(np.pi / 4.0)
        self.theta_skip: float = float(np.pi / 8.0)

        # Encoding scales (linear, non-trainable)
        self.c_z1: float = 0.10
        self.c_y: float = 0.071
        self.c_z2: float = 0.04
        self.c_beta: float = 0.06
        self.c_edge: float = 0.06
        self.c_post: float = 0.04
        if sensitivity_mode.lower() == "enhanced":
            self.c_theta: float = 0.015
        else:
            self.c_theta: float = 0.0045
        self.sensitivity_mode: str = "enhanced" if self.c_theta > 0.005 else "conservative"

        # Packaging strides per channel (coprime with 80) for unique row-use
        self._row_stride: Dict[str, int] = {
            "z1": 3,
            "y": 7,
            "z2": 11,
            "beta": 13,
            "edge": 17,
            "theta": 19,
            "post": 23,
        }
        # Chirp circular-shift strides per channel (coprime with 80)
        self._chirp_stride: Dict[str, int] = {
            "z1": 9,
            "y": 21,
            "z2": 27,
            "beta": 33,
            "edge": 39,
            "theta": 41,
            "post": 43,
        }

        # Precompute orthonormal bases B_a (rows orthonormal) and per-(layer,qubit) p-vectors
        self._channels = ("z1", "y", "z2", "beta", "edge", "theta", "post")
        self._B: Dict[str, np.ndarray] = {}
        self._precompute_bases()
        self._precompute_packaging()

    def _orthonormal_from_seed(self, seed: int, size: int) -> np.ndarray:
        # Deterministic orthonormal matrix with orthonormal rows using QR
        rng = np.random.default_rng(seed)
        S = rng.standard_normal((size, size))
        Q, _ = np.linalg.qr(S)  # columns orthonormal
        B = Q.T.copy()  # rows orthonormal
        return B.astype(np.float64, copy=False)

    def _precompute_bases(self) -> None:
        # Distinct bases per channel using different seeds
        base_seed = int(self._seed)
        for k, ch in enumerate(self._channels):
            self._B[ch] = self._orthonormal_from_seed(base_seed + 101 * (k + 1), self.n_features)

    def _balanced_chirp(self, layer: int, stride: int) -> np.ndarray:
        # Base balanced mask: 40 +1 then 40 -1, circularly shifted by layer*stride
        base = np.concatenate([np.ones(40, dtype=np.float64), -np.ones(40, dtype=np.float64)])
        shift = (layer * stride) % self.n_features
        return np.roll(base, shift)

    def _precompute_packaging(self) -> None:
        # L layers to cover 80 features using Q qubits
        Q = self.n_qubits
        F = self.n_features
        L = int(np.ceil(F / max(1, Q)))
        self._L = L
        # p-vectors per channel, per layer, per qubit
        self._p: Dict[str, np.ndarray] = {}
        for ch in self._channels:
            self._p[ch] = np.zeros((L, Q, F), dtype=np.float64)

        for ell in range(L):
            # Chirp masks per channel for this layer
            chirps = {ch: self._balanced_chirp(ell, self._chirp_stride[ch]) for ch in self._channels}
            for q in range(Q):
                pos = ((ell * Q) + q) % self.n_features
                for ch in self._channels:
                    r_stride = self._row_stride[ch]
                    r_idx = (pos + r_stride) % self.n_features
                    # p_{a,pos}^{(ell)} = (D * B_a)[r_idx, :] = chirp[r_idx] * B_a[r_idx, :]
                    self._p[ch][ell, q, :] = chirps[ch][r_idx] * self._B[ch][r_idx, :]

    def _normalize_input(self, x: np.ndarray) -> np.ndarray:
        # x in [0,1]^80 -> center and L2 rescale to ensure ||x_bar|| <= 1
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        x_hat = x - 0.5
        scale = 0.5 * np.sqrt(float(self.n_features))
        return x_hat / scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        L = self._L
        xbar = self._normalize_input(x)
        two_pi = 2.0 * np.pi

        for ell in range(L):
            # Precompute all channel inner products per qubit for this layer
            z1_vals = two_pi * self.c_z1 * (self._p["z1"][ell] @ xbar)
            y_vals = two_pi * self.c_y * (self._p["y"][ell] @ xbar)
            z2_vals = two_pi * self.c_z2 * (self._p["z2"][ell] @ xbar)
            beta_vals = two_pi * self.c_beta * (self._p["beta"][ell] @ xbar)
            dtheta_vals = two_pi * self.c_theta * (self._p["theta"][ell] @ xbar)
            post_vals = two_pi * self.c_post * (self._p["post"][ell] @ xbar)
            edge_vals = two_pi * self.c_edge * (self._p["edge"][ell] @ xbar)

            # Local single-qubit block
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=float(z1_vals[q]), wires=q)
                qml.RY(phi=float(y_vals[q]), wires=q)
                qml.RZ(phi=float(z2_vals[q]), wires=q)

            # Ring XY entanglers with data-dependent beta and small delta-theta
            edges = [(q, (q + 1) % Q) for q in range(Q)]
            for q, nbr in edges:
                theta = float(self.theta0 + dtheta_vals[q])
                beta = float(beta_vals[q])
                qml.IsingXX(phi=theta * np.cos(beta), wires=[q, nbr])
                qml.IsingYY(phi=theta * np.sin(beta), wires=[q, nbr])

            # Optional long-range skip XY at fixed theta=pi/8, beta=0 (only XX component)
            if self.enable_skip_xy and Q > 2:
                # Unique pairs (q, q+Q//2) for even Q; for odd Q, this forms a well-defined wrap pairing
                used = set()
                for q in range(Q):
                    partner = (q + (Q // 2)) % Q
                    if q == partner:
                        continue
                    pair = tuple(sorted((q, partner)))
                    if pair in used:
                        continue
                    used.add(pair)
                    qml.IsingXX(phi=self.theta_skip, wires=list(pair))

            # Edge ZZ phases per ring edge
            for q, nbr in edges:
                qml.IsingZZ(phi=float(edge_vals[q]), wires=[q, nbr])

            # Post-entangler local RZ re-injection
            for q in range(Q):
                qml.RZ(phi=float(post_vals[q]), wires=q)
