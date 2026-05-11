import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Tuple


class ALTYYXXG2CRRQRFeatureMap(BaseFeatureMap):
    """ALT-YY|XX-G2C-RRQR feature map.

    Alternates YY/XX entanglers with data re-uploading. Implements deterministic
    Q-grid rationalization, per-row conditioning, and per-row additive offsets.
    Works with any number of qubits; evaluation will use n_qubits=10.

    Args:
        n_qubits (int): number of qubits
        depth (int | None): number of alternating encoding/entangling layers; if None, set using slots-per-qubit heuristic
        beta_scale (float): global scaling for encoding strength
        beta_eps (float): half-width of per-row randomized scaling window around 1.0 (via Halton sequence)
        q (int): Q-grid denominator for rationalizing alpha-family coefficients
        use_offsets (bool): enable per-row additive alpha offsets (delta_r)
        use_conditioning (bool): enable per-row multiplicative conditioning (mu_r)
        seed (int): deterministic seed for internal deterministic shifts
    """

    # fixed design constants (non-essential hyperparameters)
    TOTAL_FEATURES: int = 80
    Q2_OFFSETS: int = 65_537
    Q3_COND: int = 1_000_000

    def __init__(
        self,
        n_qubits: int,
        depth: int | None = None,
        beta_scale: float = 1.0,
        beta_eps: float = 0.08,
        q: int = 409,
        use_offsets: bool = True,
        use_conditioning: bool = True,
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta_scale: float = float(beta_scale)
        self.beta_eps: float = float(beta_eps)
        self.q: int = int(q)
        self.use_offsets: bool = bool(use_offsets)
        self.use_conditioning: bool = bool(use_conditioning)
        self.seed: int = int(seed)

        # slots per qubit for 80 features
        self._slots_per_qubit: int = int(math.ceil(self.TOTAL_FEATURES / max(1, self.n_qubits)))
        # default depth heuristic
        if depth is None:
            # encourage sufficient re-uploading; moderate depth to control norms
            self.depth: int = max(3, math.ceil(self._slots_per_qubit / 2))
        else:
            self.depth: int = int(depth)

        # alpha families (rationalized by Q-grid)
        # use incommensurate bases then rationalize by denominator q
        self.alpha_single_z: float = self._rq(self.q, math.sqrt(2.0) / 8.0)
        self.alpha_single_y: float = self._rq(self.q, math.sqrt(3.0) / 8.0)
        self.alpha_xx: float = self._rq(self.q, math.sqrt(5.0) / 8.0)
        self.alpha_yy: float = self._rq(self.q, math.sqrt(7.0) / 8.0)

        # deterministic per-qubit shifts used in slot-cycler
        rng = np.random.default_rng(self.seed)
        self._sq_shift: np.ndarray = rng.integers(low=0, high=max(1, self._slots_per_qubit), size=self.n_qubits)

    # ------------------------ helpers ------------------------
    @staticmethod
    def _rq(q: int, val: float) -> float:
        """Rationalize val to nearest multiple of 1/q."""
        return round(val * q) / float(q)

    @staticmethod
    def _halton(index: int, base: int = 2) -> float:
        """Simple Halton radical-inverse sequence (index>=1)."""
        f, r, i = 1.0, 0.0, index
        while i > 0:
            f /= base
            r += f * (i % base)
            i //= base
        return r

    def _row_factors(self, r: int) -> Tuple[float, float, float]:
        """Compute (beta_r, mu_r, delta_r) for row r."""
        # per-row beta around 1.0 via Halton -> map to [1-eps,1+eps]
        b = 1.0 + (2.0 * self._halton(r + 1, base=2) - 1.0) * self.beta_eps
        beta_r = self.beta_scale * b
        # deterministic conditioning mu_r
        if self.use_conditioning:
            s_r = (r % 101) - 50
            mu_r = 1.0 + s_r / float(self.Q3_COND)
        else:
            mu_r = 1.0
        # deterministic additive offset delta_r
        delta_r = (r / float(self.Q2_OFFSETS)) if self.use_offsets else 0.0
        return beta_r, mu_r, delta_r

    def _slot_index(self, q_idx: int, layer: int, rshift: int) -> int:
        """Compute feature slot index k in [0, slots_per_qubit-1] using a slot-cycler."""
        # k(q,p,r) = 1 + ((p-1) + s_q + (r-1)) mod f; implemented 0-based
        s_q = int(self._sq_shift[q_idx])
        k0 = (layer + s_q + rshift) % self._slots_per_qubit
        return k0

    def _feature_index(self, q_idx: int, layer: int, rshift: int) -> int:
        """Map (q, layer, rshift) to a feature in [0, TOTAL_FEATURES-1] with wrap-around."""
        k = self._slot_index(q_idx=q_idx, layer=layer, rshift=rshift)
        idx = q_idx * self._slots_per_qubit + k
        # wrap to available features [0, 79]
        return int(idx % self.TOTAL_FEATURES)

    # ------------------------ circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize input to 80 features and center to [-0.5, 0.5]
        x = np.asarray(x).reshape(-1)
        if x.size < self.TOTAL_FEATURES:
            x80 = np.zeros(self.TOTAL_FEATURES, dtype=float)
            x80[: x.size] = x
        else:
            x80 = x[: self.TOTAL_FEATURES]
        # center
        x80 = x80 - 0.5

        n = self.n_qubits
        two_pi = 2.0 * np.pi

        # initial Hadamards
        for w in range(n):
            qml.Hadamard(wires=w)

        r_id = 0  # global row counter for deterministic factors

        for p in range(self.depth):
            # Single-qubit Z encodings
            for q_idx in range(n):
                beta_r, mu_r, delta_r = self._row_factors(r=r_id)
                f_idx = self._feature_index(q_idx=q_idx, layer=p, rshift=0)
                L = x80[f_idx]
                theta = two_pi * (self.alpha_single_z + delta_r) * beta_r * mu_r * L
                qml.RZ(phi=theta, wires=q_idx)
                r_id += 1

            # Single-qubit Y encodings (re-upload)
            for q_idx in range(n):
                beta_r, mu_r, delta_r = self._row_factors(r=r_id)
                # use a different slot via rshift=1
                f_idx = self._feature_index(q_idx=q_idx, layer=p, rshift=1)
                L = x80[f_idx]
                theta = two_pi * (self.alpha_single_y + delta_r) * beta_r * mu_r * L
                qml.RY(phi=theta, wires=q_idx)
                r_id += 1

            # Entangling ring with data-conditioned angles
            if p % 2 == 0:
                # YY ring
                for q_idx in range(n):
                    a = q_idx
                    b = (q_idx + 1) % n
                    beta_r, mu_r, delta_r = self._row_factors(r=r_id)
                    # use local features from both qubits with opposite signs
                    f_a = self._feature_index(q_idx=a, layer=p, rshift=2)
                    f_b = self._feature_index(q_idx=b, layer=p, rshift=3)
                    L = (x80[f_a] + x80[f_b])  # YY: symmetric combination
                    theta = two_pi * (self.alpha_yy + delta_r) * beta_r * mu_r * L
                    qml.IsingYY(phi=theta, wires=[a, b])
                    r_id += 1
            else:
                # XX ring
                for q_idx in range(n):
                    a = q_idx
                    b = (q_idx + 1) % n
                    beta_r, mu_r, delta_r = self._row_factors(r=r_id)
                    f_a = self._feature_index(q_idx=a, layer=p, rshift=2)
                    f_b = self._feature_index(q_idx=b, layer=p, rshift=3)
                    L = (x80[f_a] - x80[f_b])  # XX: antisymmetric combination
                    theta = two_pi * (self.alpha_xx + delta_r) * beta_r * mu_r * L
                    qml.IsingXX(phi=theta, wires=[a, b])
                    r_id += 1
