import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Dict


class IL_EC3_FFT_05FeatureMap(BaseFeatureMap):
    """IL-EC3-FFT-0p5 (final) feature map.

    Deterministic, device-agnostic feature map implementing:
    - Per-layer single-qubit encoders (A/B alternation):
      A: RX(alpha_A*kappa_f*x_f) then RZ(beta_A*kappa_f*x_f)
      B: RY(alpha_B*kappa_f*x_f) then RZ(beta_B*kappa_f*x_f)
    - One perfect matching per layer (circle method 1-factorization)
    - Pairwise EC3 tri-colour RZZ entanglers: ZZ, ZX, XZ by basis changes (H)
    - FFT-inspired feature scheduling via powers-of-two strides per layer
    - Deterministic linear scaling kappa_f from target_angle and MAD defaults

    Args:
        n_qubits (int): number of qubits (device wires)
        layers (int, optional): number of logical layers. Defaults to 12.
        target_angle (float, optional): target angle used to compute per-feature
            scale kappa_f via kappa_f = clamp(target_angle/(MAD+eps), kmin, kmax).
            Defaults to 0.25.
        center_data (bool, optional): if True, center inputs around 0.5.
            Defaults to True.
    """

    def __init__(self, n_qubits: int, layers: int = 12, target_angle: float = 0.25, center_data: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.target_angle: float = float(target_angle)
        self.center_data: bool = bool(center_data)

        # Fixed constants per design (not exposed to __init__)
        self.alpha_A: float = float(np.pi / 2)            # A-layer RX strength
        self.beta_A: float = float(np.pi)                 # A-layer RZ strength
        self.alpha_B: float = float(np.pi / np.sqrt(2))   # B-layer RY strength
        self.beta_B: float = float(np.pi / np.sqrt(3))    # B-layer RZ strength
        self.gamma: float = float(np.pi / 4)              # pairwise RZZ strength
        self._mad_default: float = 0.25                   # MAD for Uniform[0,1]
        self._median_default: float = 0.5                 # median for Uniform[0,1]
        self._kappa_min: float = 0.25                     # clip lower bound
        self._kappa_max: float = 2.5                      # clip upper bound
        self._eps: float = 1e-8

        # Precompute deterministic perfect matchings for given n_qubits
        self._matchings: List[List[Tuple[int, int]]] = self._circle_method_matchings(self.n_qubits)

        # Cache for per-dimension kappa vectors
        self._kappa_cache: Dict[int, np.ndarray] = {}

    def _circle_method_matchings(self, F: int) -> List[List[Tuple[int, int]]]:
        """Deterministic 1-factorization (circle method) producing F-1 rounds for even F.
        For odd F, a dummy vertex is added and pairs containing it are discarded.
        Returns a list of perfect matchings (each is a list of (u,v) pairs).
        """
        if F <= 1:
            return [[]]

        is_odd = (F % 2 == 1)
        n = F + 1 if is_odd else F
        vertices = list(range(n))
        rounds: List[List[Tuple[int, int]]] = []

        for _ in range(n - 1):
            pairs: List[Tuple[int, int]] = []
            for i in range(n // 2):
                a = vertices[i]
                b = vertices[n - 1 - i]
                if not is_odd or (a != n - 1 and b != n - 1):
                    if a < F and b < F:
                        u, v = (a, b) if a < b else (b, a)
                        pairs.append((u, v))
            rounds.append(sorted(pairs))
            # rotate all but the first vertex
            vertices = [vertices[0]] + [vertices[-1]] + vertices[1:-1]
        return rounds if rounds else [[]]

    def _fft_steps(self, n_features: int) -> List[int]:
        """Deterministic powers-of-two stride sequence for FFT-like scheduling."""
        steps: List[int] = []
        s = 1
        while s < max(2, n_features):
            steps.append(s)
            s *= 2
            if len(steps) > 32:  # safety cap
                break
        if not steps:
            steps = [1]
        return steps

    def _get_kappa(self, n_features: int) -> np.ndarray:
        """Compute or fetch cached per-feature kappa scaling, deterministically."""
        if n_features in self._kappa_cache:
            return self._kappa_cache[n_features]
        mad = self._mad_default
        kappa_val = self.target_angle / (mad + self._eps)
        kappa_val = float(np.clip(kappa_val, self._kappa_min, self._kappa_max))
        kappa = np.full(shape=(n_features,), fill_value=kappa_val, dtype=float)
        self._kappa_cache[n_features] = kappa
        return kappa

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        F: int = self.n_qubits
        if F <= 0:
            return

        n_features: int = int(x.shape[0])
        kappa: np.ndarray = self._get_kappa(n_features)
        median: float = self._median_default
        xx = x.astype(float)
        if self.center_data:
            xx = xx - median

        steps = self._fft_steps(n_features)
        n_match = len(self._matchings)

        for layer in range(self.layers):
            is_A_layer = (layer % 2 == 0)
            s_l = steps[layer % len(steps)]

            # Determine per-wire feature index for this layer (FFT-like schedule)
            f_map: List[int] = [int((j * s_l + layer) % n_features) for j in range(F)]

            # Single-qubit encoders
            if is_A_layer:
                for j in range(F):
                    f_idx = f_map[j]
                    scale = kappa[f_idx]
                    theta_rx = self.alpha_A * scale * xx[f_idx]
                    theta_rz = self.beta_A * scale * xx[f_idx]
                    qml.RX(phi=theta_rx, wires=j)
                    qml.RZ(phi=theta_rz, wires=j)
            else:
                for j in range(F):
                    f_idx = f_map[j]
                    scale = kappa[f_idx]
                    theta_ry = self.alpha_B * scale * xx[f_idx]
                    theta_rz = self.beta_B * scale * xx[f_idx]
                    qml.RY(phi=theta_ry, wires=j)
                    qml.RZ(phi=theta_rz, wires=j)

            # One perfect matching per layer (deterministic rotation through list)
            pairs = self._matchings[layer % n_match] if n_match > 0 else []

            # EC3 tri-colour pattern: ZZ, ZX, XZ cycles
            tri = layer % 3
            for (u, v) in pairs:
                fu, fv = f_map[u], f_map[v]
                ku, kv = kappa[fu], kappa[fv]
                xu, xv = xx[fu], xx[fv]
                kpair = 0.5 * (ku + kv)

                if tri == 0:  # ZZ
                    s_val = (xu + xv)
                    angle = self.gamma * kpair * s_val
                    qml.IsingZZ(phi=angle, wires=[u, v])
                elif tri == 1:  # ZX (H on v)
                    qml.Hadamard(wires=v)
                    s_val = (xu - xv)
                    angle = self.gamma * kpair * s_val
                    qml.IsingZZ(phi=angle, wires=[u, v])
                    qml.Hadamard(wires=v)
                else:  # XZ (H on u)
                    qml.Hadamard(wires=u)
                    s_val = (-xu + xv)
                    angle = self.gamma * kpair * s_val
                    qml.IsingZZ(phi=angle, wires=[u, v])
                    qml.Hadamard(wires=u)
