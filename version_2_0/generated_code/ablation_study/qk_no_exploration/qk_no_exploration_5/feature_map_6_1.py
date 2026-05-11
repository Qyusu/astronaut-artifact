import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml


class LT3SigmaDeltaYYXXGPruneSpectralSafeV2FeatureMap(BaseFeatureMap):
    """LT3-ΣΔ–YY+XX-GPrune-SpectralSafe-v2 feature map.

    Design summary:
    - 3-layer (default) leaky ΣΔ preprocessed angle encoding with deterministic quantization+dither.
    - Per-layer single-qubit RX/RY/RZ with data-dependent angles from structured random projections.
    - Ring entanglers using IsingXX and IsingYY with per-edge, per-layer projected angles.
    - Spectral safety via normalization and angle clipping; gate pruning via thresholding on small angles.
    - Fully dynamic with respect to the number of qubits.

    Args:
        n_qubits (int): number of qubits
        num_layers (int, optional): number of encoding/entangling layers (circuit depth). Defaults to 3.
        single_scale (float, optional): amplitude scale for single-qubit rotations. Defaults to 1.6.
        ent_scale (float, optional): base amplitude scale for two-qubit entanglers. Defaults to 0.9.
        prune_tol (float, optional): threshold below which two-qubit gates are pruned. Defaults to 0.02.
        quantization_Q (int, optional): rationalization denominator Q for input quantization. Defaults to 211.
        dither_eps (float, optional): deterministic dither amplitude added before quantization. Defaults to 1/32.
    """

    def __init__(
        self,
        n_qubits: int,
        num_layers: int = 3,
        single_scale: float = 1.6,
        ent_scale: float = 0.9,
        prune_tol: float = 0.02,
        quantization_Q: int = 211,
        dither_eps: float = 1.0 / 32.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.num_layers: int = max(1, int(num_layers))
        self.single_scale: float = float(single_scale)
        self.ent_scale: float = float(ent_scale)
        self.prune_tol: float = float(prune_tol)
        self.quantization_Q: int = int(quantization_Q)
        self.dither_eps: float = float(dither_eps)

        # fixed design constants (not exposed as init args)
        self.input_dim: int = 80  # PCA-compressed MNIST input dimension
        self._leak: float = 0.85  # leaky integrator coefficient (ΣΔ)
        self._single_clip: float = 1.7  # spectral-safe clip for single-qubit angles
        self._ent_clip: float = 1.2  # spectral-safe clip for entangler angles
        self._seed_base: int = 1337  # deterministic seed base for weight generation

        # topology: ring entanglement
        self.edges = [(i, (i + 1) % self.n_qubits) for i in range(self.n_qubits)]

        # precompute structured random projection weights
        self._init_weights()

    # -------------------- internal utilities --------------------
    def _init_weights(self) -> None:
        """Deterministically initialize projection weights for single- and two-qubit angles."""
        L = self.num_layers
        Q = self.n_qubits
        d = self.input_dim

        # single-qubit weights: (L, Q, 3 axes, d)
        self.w_single = np.empty((L, Q, 3, d), dtype=float)
        for l in range(L):
            for q in range(Q):
                for axis in range(3):  # 0:X, 1:Y, 2:Z
                    seed = (
                        self._seed_base
                        + 1000003 * l
                        + 9176 * q
                        + 73 * (axis + 1)
                    ) & 0xFFFFFFFF
                    rng = np.random.RandomState(seed)
                    signs = rng.choice([-1.0, 1.0], size=d)
                    # L2-normalized Rademacher vector (norm = 1)
                    self.w_single[l, q, axis] = signs / np.sqrt(d)

        # pair weights for entanglers: (L, |E|, 2 gates (XX,YY), d)
        E = len(self.edges)
        self.w_pair = np.empty((L, E, 2, d), dtype=float)
        for l in range(L):
            for e_idx in range(E):
                for gtype in range(2):  # 0:XX, 1:YY
                    seed = (
                        self._seed_base
                        + 2000003 * l
                        + 27183 * (e_idx + 1)
                        + 193 * (gtype + 1)
                    ) & 0xFFFFFFFF
                    rng = np.random.RandomState(seed)
                    signs = rng.choice([-1.0, 1.0], size=d)
                    self.w_pair[l, e_idx, gtype] = signs / np.sqrt(d)

    def _quantize_dither(self, x: np.ndarray) -> np.ndarray:
        """Deterministic rationalization with dither and clipping to [0,1]."""
        v = np.clip(np.asarray(x, dtype=float).reshape(-1), 0.0, 1.0)
        # golden-angle phase dither
        idx = np.arange(v.size, dtype=float) + 1.0
        phi = (np.sqrt(5.0) - 1.0) / 2.0
        dither = self.dither_eps * np.sin(2.0 * np.pi * phi * idx)
        v = np.clip(v + dither, 0.0, 1.0)
        v = np.round(self.quantization_Q * v) / float(self.quantization_Q)
        return np.clip(v, 0.0, 1.0)

    def _sigma_delta_stream(self, v: np.ndarray) -> np.ndarray:
        """Leaky ΣΔ pre-emphasis around 0.5 to enhance informative low-frequency content.
        Produces a zero-centered stream used by linear projections.
        """
        centered = v - 0.5
        z = np.empty_like(centered)
        s = 0.0
        leak = self._leak
        for i in range(centered.size):
            s = leak * s + centered[i]
            z[i] = s
        # scale to unit RMS for spectral safety
        rms = np.sqrt(np.mean(z * z) + 1e-12)
        z *= (1.0 / rms)
        return z

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map using YY+XX entanglers and ΣΔ-processed angles.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess: quantize+dither then leaky ΣΔ stream, unit-RMS
        v = self._quantize_dither(x)
        z = self._sigma_delta_stream(v)

        # layer-wise encoding
        for l in range(self.num_layers):
            # single-qubit angles (clipped for spectral safety)
            for q in range(self.n_qubits):
                thx = self.single_scale * float(np.dot(self.w_single[l, q, 0], z))
                thy = self.single_scale * float(np.dot(self.w_single[l, q, 1], z))
                thz = self.single_scale * float(np.dot(self.w_single[l, q, 2], z))

                thx = float(np.clip(thx, -self._single_clip, self._single_clip))
                thy = float(np.clip(thy, -self._single_clip, self._single_clip))
                thz = float(np.clip(thz, -self._single_clip, self._single_clip))

                qml.RY(phi=thy, wires=int(q))
                qml.RZ(phi=thz, wires=int(q))
                qml.RX(phi=thx, wires=int(q))

            # two-qubit entanglers on ring with pruning; alternate order per layer
            scale_layer = self.ent_scale / np.sqrt(l + 1.0)
            if (l % 2) == 0:
                # YY then XX
                for e_idx, (i, j) in enumerate(self.edges):
                    ph_yy = scale_layer * float(np.dot(self.w_pair[l, e_idx, 1], z))
                    ph_yy = float(np.clip(ph_yy, -self._ent_clip, self._ent_clip))
                    if abs(ph_yy) > self.prune_tol:
                        qml.IsingYY(phi=ph_yy, wires=(int(i), int(j)))
                for e_idx, (i, j) in enumerate(self.edges):
                    ph_xx = scale_layer * float(np.dot(self.w_pair[l, e_idx, 0], z))
                    ph_xx = float(np.clip(ph_xx, -self._ent_clip, self._ent_clip))
                    if abs(ph_xx) > self.prune_tol:
                        qml.IsingXX(phi=ph_xx, wires=(int(i), int(j)))
            else:
                # XX then YY
                for e_idx, (i, j) in enumerate(self.edges):
                    ph_xx = scale_layer * float(np.dot(self.w_pair[l, e_idx, 0], z))
                    ph_xx = float(np.clip(ph_xx, -self._ent_clip, self._ent_clip))
                    if abs(ph_xx) > self.prune_tol:
                        qml.IsingXX(phi=ph_xx, wires=(int(i), int(j)))
                for e_idx, (i, j) in enumerate(self.edges):
                    ph_yy = scale_layer * float(np.dot(self.w_pair[l, e_idx, 1], z))
                    ph_yy = float(np.clip(ph_yy, -self._ent_clip, self._ent_clip))
                    if abs(ph_yy) > self.prune_tol:
                        qml.IsingYY(phi=ph_yy, wires=(int(i), int(j)))

        # no measurements here; feature map only builds the unitary circuit
        return None
