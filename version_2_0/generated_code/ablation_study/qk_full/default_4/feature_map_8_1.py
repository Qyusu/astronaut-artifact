import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class IDAXAltMaskMixCPFeatureMap(BaseFeatureMap):
    """IDAX-AltMaskMix-CP feature map.

    Orthonormal projection banks (W: DCT-II, V: DCT-IV), analytic angle scales (no wrapping),
    and provable permutation-based time-multiplexed assignment covering all 80 PCA features.

    Args:
        n_qubits (int): number of qubits
        repeats (int, optional): repetitions of the time-multiplexed cover (depth multiplier). Defaults to 1.
        amplitude_scale (float, optional): global scale applied to analytic alpha bounds. Defaults to 1.0.
        entangler_angle (float, optional): ZZ entangler angle per layer. Defaults to np.pi/4.
        perm_a (int, optional): stride for permutation pi(s)=(a*s+b) mod 80 with gcd(a,80)=1. Defaults to 17.
        perm_b (int, optional): offset for permutation pi(s)=(a*s+b) mod 80. Defaults to 7.
    """

    # fixed data dimension after PCA
    D: int = 80

    # fixed mask shifts (orthogonality-friendly cyclic shifts)
    _MASK_SHIFT_RS: int = 13
    _MASK_SHIFT_CH: int = 21

    def __init__(
        self,
        n_qubits: int,
        repeats: int = 1,
        amplitude_scale: float = 1.0,
        entangler_angle: float = math.pi / 4.0,
        perm_a: int = 17,
        perm_b: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.repeats: int = max(1, int(repeats))
        self.amplitude_scale: float = float(amplitude_scale)
        self.entangler_angle: float = float(entangler_angle)
        self.perm_a: int = int(perm_a)
        self.perm_b: int = int(perm_b)

        # analytic bound for centered inputs x_c in [-0.5,0.5]^D
        self._B: float = 0.5 * math.sqrt(self.D)
        # canonical no-wrap scales
        self.alpha_z: float = (math.pi / (2.0 * self._B)) * self.amplitude_scale
        self.alpha_y: float = (math.pi / (4.0 * self._B)) * self.amplitude_scale

        # construct orthonormal banks W (DCT-II) and V (DCT-IV)
        self.W: np.ndarray = self._dct2_basis(self.D)
        self.V: np.ndarray = self._dct4_basis(self.D)

        # precompute two balanced +/-1 masks (RS and CH) over 80 dims
        self.mask_rs: np.ndarray = self._make_mask_rs(self.D)  # alternating +1,-1
        self.mask_ch: np.ndarray = self._make_mask_ch(self.D)  # [1,1,-1,-1] pattern

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = self.n_qubits
        D: int = self.D
        # center features: x_c in [-0.5, 0.5]
        x_c: np.ndarray = x.astype(float) - 0.5

        # layers needed to cover all 80 coordinates at least once (time-multiplexed)
        L_cover: int = int(math.ceil(D / max(1, Q)))
        total_layers: int = L_cover * self.repeats

        for ell in range(total_layers):
            ell_mod: int = ell % L_cover
            rep_idx: int = ell // L_cover

            # effective permutation offset per repeat (keeps gcd(a,80)=1, 11 is coprime to 80)
            b_eff: int = (self.perm_b + 11 * rep_idx) % D

            # apply Hadamards (layer input spread)
            for q in range(Q):
                qml.Hadamard(wires=q)

            # build layer mask (alternate RS/CH; cyclic shifts per layer)
            if (ell_mod % 2) == 0:
                base_mask = self.mask_rs
                shift = self._MASK_SHIFT_RS
            else:
                base_mask = self.mask_ch
                shift = self._MASK_SHIFT_CH
            layer_mask = np.roll(base_mask, int(shift * ell_mod))

            # local encoders: RZ (Z-bank), RY (Y-bank)
            for q in range(Q):
                s = ell_mod * Q + q
                if s < D:
                    idx = (self.perm_a * s + b_eff) % D
                    w_row = self.W[idx, :]
                    v_row = self.V[idx, :]
                    a_z = float(np.dot(w_row * layer_mask, x_c))
                    a_y = float(np.dot(v_row * layer_mask, x_c))
                    theta_z = 2.0 * self.alpha_z * a_z
                    theta_y = 2.0 * self.alpha_y * a_y
                    qml.RZ(phi=theta_z, wires=q)
                    qml.RY(phi=theta_y, wires=q)
                # if s >= D: slot unused this layer; skip rotations

            # entangling ring with fixed ZZ angle
            if Q >= 2:
                for q in range(Q - 1):
                    qml.IsingZZ(phi=self.entangler_angle, wires=[q, q + 1])
                qml.IsingZZ(phi=self.entangler_angle, wires=[Q - 1, 0])

            # lightweight mixer (fixed S phase per qubit)
            for q in range(Q):
                qml.S(wires=q)

    # -----------------------------
    # helpers: orthonormal banks and masks
    # -----------------------------
    @staticmethod
    def _dct2_basis(N: int) -> np.ndarray:
        # Orthonormal DCT-II basis, shape (N,N)
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        c = np.sqrt(2.0 / N) * np.ones((N, 1), dtype=float)
        c[0, 0] = np.sqrt(1.0 / N)
        mat = np.cos((math.pi / N) * (n + 0.5) * k)
        return c * mat

    @staticmethod
    def _dct4_basis(N: int) -> np.ndarray:
        # Orthonormal DCT-IV basis, shape (N,N)
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        scale = math.sqrt(2.0 / N)
        mat = np.cos((math.pi / N) * (n + 0.5) * (k + 0.5))
        return scale * mat

    @staticmethod
    def _make_mask_rs(N: int) -> np.ndarray:
        # alternating +1, -1 pattern
        return np.where((np.arange(N) % 2) == 0, 1.0, -1.0)

    @staticmethod
    def _make_mask_ch(N: int) -> np.ndarray:
        # periodic [1, 1, -1, -1] pattern
        base = np.array([1.0, 1.0, -1.0, -1.0], dtype=float)
        reps = int(math.ceil(N / 4.0))
        mask = np.tile(base, reps)[:N]
        return mask
