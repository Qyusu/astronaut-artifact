import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math


class CWHIPFeatureMap(BaseFeatureMap):
    """C-WHIP: Chirp‑Modulated Walsh–Hadamard Interference Phases feature map.

    This circuit dynamically adapts to any number of qubits Q. It time-multiplexes
    an 80-D orthonormal projection bank across layers, with layer-dependent
    deterministic chirp sign modulations, followed by a stable ring entangler.

    Args:
        n_qubits (int): Number of qubits (wires).
        extra_layers (int, optional): Additional layers beyond coverage L=ceil(80/Q).
            Defaults to 0.
        ring_strength (float, optional): ZZ ring entangling strength ζ per layer.
            The implemented IsingZZ angle is set to -2*ζ to match e^{i ζ ZZ} in the idea.
            Defaults to math.pi/4.
        rx_angle (float, optional): Final RX rotation angle per layer. Defaults to math.pi/2.

    Notes:
        - No trainable parameters are introduced.
        - Input x must be shape (80,) with values in [0,1].
    """

    def __init__(
        self,
        n_qubits: int,
        extra_layers: int = 0,
        ring_strength: float = math.pi / 4,
        rx_angle: float = math.pi / 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.extra_layers: int = int(extra_layers)
        self.ring_strength: float = float(ring_strength)
        self.rx_angle: float = float(rx_angle)

        # total layers: base coverage L plus optional extras
        base_layers = int(math.ceil(80 / max(1, n_qubits)))
        self.layers: int = base_layers + self.extra_layers

        # Precompute an 80x80 orthonormal "Walsh-like" row basis derived from
        # sequency-ordered ±1 patterns using QR to enforce orthonormal rows.
        self._W: np.ndarray = self._build_walsh_row_basis(n_features=80)

        # constants for chirp
        self._phi: float = (1.0 + math.sqrt(5.0)) / 2.0
        self._n_features: int = 80
        self._two_pi: float = 2.0 * math.pi
        # Map ring strength ζ to IsingZZ parameter phi = -2ζ for e^{i ζ ZZ}
        self._zz_phi: float = -2.0 * self.ring_strength

    def _build_walsh_row_basis(self, n_features: int) -> np.ndarray:
        """Construct an orthonormal 80x80 row basis from sequency-ordered Walsh signs.

        We form an 80x80 sign matrix using a Walsh definition based on Gray coding
        (truncated to 80), then apply QR on the transpose and return Q^T to obtain
        orthonormal rows while preserving the original row order as much as possible.
        """
        m_bits = int(math.ceil(math.log2(n_features)))

        def _gray_code(i: int) -> int:
            return i ^ (i >> 1)

        def _parity(x: int) -> int:
            # number of ones modulo 2
            return bin(x).count("1") & 1

        # Build sign matrix S with sequency-ordered rows
        S = np.empty((n_features, n_features), dtype=float)
        for r in range(n_features):
            gr = _gray_code(r)
            for j in range(n_features):
                # Walsh sign via parity of AND of gray(row) and column index
                S[r, j] = 1.0 if _parity(gr & j) == 0 else -1.0

        # Orthonormalize rows via QR on transpose
        Q_cols, _ = np.linalg.qr(S.T)
        W_rows = Q_cols.T  # rows are orthonormal
        return W_rows.astype(float, copy=False)

    def _chirp_signs(self, layer_index: int) -> np.ndarray:
        """Compute chirp diagonal signs c^(ℓ) of length 80 with
        c_j = sign(cos(2π(α_ℓ j + β_ℓ j^2/80)))."""
        ell = layer_index + 1  # layers are 1-indexed in the idea
        alpha = (ell / self._phi) % 1.0
        beta = (ell / math.sqrt(2.0)) % 1.0
        j = np.arange(self._n_features, dtype=float)
        phase = self._two_pi * (alpha * j + beta * (j * j) / self._n_features)
        c = np.cos(phase)
        # sign: +1 if >=0 else -1 (cos==0 is extremely rare; map to +1)
        signs = np.where(c >= 0.0, 1.0, -1.0)
        return signs

    def _layer_angles(self, x_centered: np.ndarray, layer_index: int) -> np.ndarray:
        """Compute per-qubit RZ angles θ_q^(ℓ) for a given layer."""
        # Apply chirp modulation to columns (right-multiply by D^(ℓ))
        c = self._chirp_signs(layer_index=layer_index)
        Wc = self._W * c[np.newaxis, :]  # row-wise scale by column signs

        # Assign distinct rows across qubits with wrap-around
        thetas = np.empty(self.n_qubits, dtype=float)
        for q in range(self.n_qubits):
            row_idx = (layer_index * self.n_qubits + q) % self._n_features
            proj = float(np.dot(Wc[row_idx], x_centered))
            thetas[q] = self._two_pi * proj
        return thetas

    def _apply_ring_zz(self) -> None:
        """Apply a nearest-neighbor ZZ ring entangler with periodic boundary."""
        for q in range(self.n_qubits):
            q_next = (q + 1) % self.n_qubits
            qml.IsingZZ(phi=self._zz_phi, wires=[q, q_next])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the C-WHIP quantum feature map circuit.

        Args:
            x (np.ndarray): Input data sample of shape (80,), values in [0, 1].
        """
        # Center the input
        x_centered = np.asarray(x, dtype=float).reshape(-1) - 0.5

        for ell in range(self.layers):
            # H^\otimes Q
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)

            # RZ(θ_q^(ℓ)) on each qubit
            thetas = self._layer_angles(x_centered=x_centered, layer_index=ell)
            for w, theta in enumerate(thetas):
                qml.RZ(phi=theta, wires=w)

            # ZZ ring entangler with strength ζ (mapped to IsingZZ phi=-2ζ)
            self._apply_ring_zz()

            # RX(π/2) on each qubit for mixing
            for w in range(self.n_qubits):
                qml.RX(phi=self.rx_angle, wires=w)
