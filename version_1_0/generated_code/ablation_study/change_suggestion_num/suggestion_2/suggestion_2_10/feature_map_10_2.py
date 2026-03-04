import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedCompositeModuloMapWithFixedPeriodicity(BaseFeatureMap):
    """
    Optimized Composite Modulo Map with Fixed Periodicity

    This feature map encodes an 80-dimensional input vector onto an n-qubit system (typically 10 qubits)
    using an overlapping sliding window defined by s(l, j) = (3*l + j) mod 80. This continuously re-uploads the
    80 PCA-reduced features, ensuring that local feature correlations are maintained.

    The rotation encoding is strictly linear and non-trainable. For each layer l and each qubit j:
      - If l is even:
          * Apply RY with angle computed as (beta * s'_beta * v * x) mod 2π
          * Apply RX with angle computed as (alpha * s'_alpha * v * x) mod 2π
      - If l is odd:
          * Apply RZ with angle computed as (gamma * s'_gamma * v * x) mod 2π
          * Apply RX with angle computed as (alpha * s'_alpha * v * x) mod 2π

    Here, v is the (unnormalized) PCA variance factor corresponding to the selected feature. 
    The scaling constants s'_alpha, s'_beta, and s'_gamma (passed as s_alpha, s_beta, and s_gamma) fine-tune
    the rotation angles. The modulo operation ensures angles remain within [0, 2π), preventing aliasing.

    The entanglement schedule is fixed and periodic:
      - Every 4th layer (l mod 4 == 0): full all-to-all connectivity is applied using CNOT gates between every
        pair of qubits.
      - Other layers: a composite entanglement block is employed that integrates three connectivity patterns:
            1. Nearest-neighbor ring (with periodic boundary conditions),
            2. Long-range connections (linking qubits separated by half the total number of qubits), and
            3. Star connectivity (using qubit 0 as the hub).

    An optional data calibration step (e.g., normalizing the PCA variance factors) can be introduced
    without altering the non-trainable linear structure, though it is not implemented here.

    Args:
        BaseFeatureMap: Base class for feature maps.
    """

    def __init__(
        self,
        n_qubits: int,
        s_alpha: float = 1.0,  # Scaling constant for RX rotations (s'_alpha)
        s_beta: float = 1.0,   # Scaling constant for RY rotations in even layers (s'_beta)
        s_gamma: float = 1.0,  # Scaling constant for RZ rotations in odd layers (s'_gamma)
        num_layers: int = 10,
        variance_factors: np.ndarray = None
    ) -> None:
        """Initialize the Optimized Composite Modulo Map with Fixed Periodicity.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for an 80-dimensional input).
            s_alpha (float, optional): Scaling constant for RX rotation. Defaults to 1.0.
            s_beta (float, optional): Scaling constant for RY rotation in even layers. Defaults to 1.0.
            s_gamma (float, optional): Scaling constant for RZ rotation in odd layers. Defaults to 1.0.
            num_layers (int, optional): Total number of layers in the circuit. Defaults to 10.
            variance_factors (np.ndarray, optional): An 80-dimensional array of unnormalized PCA variance factors.
                                                     If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.s_alpha: float = s_alpha
        self.s_beta: float = s_beta
        self.s_gamma: float = s_gamma
        self.num_layers: int = num_layers
        self.input_dim: int = 80  # Fixed input dimensionality

        # If no variance factors are provided, use an array of ones
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Composite Modulo Map with Fixed Periodicity.

        For each layer l (0 <= l < num_layers) and for each qubit j (0 <= j < n_qubits):
          - Determine the feature index: (3*l + j) mod 80.
          - For even layers:
                * Compute the RY rotation angle: (s_beta * variance * x) mod 2π
                * Compute the RX rotation angle: (s_alpha * variance * x) mod 2π
                * Apply RY first followed by RX.
          - For odd layers:
                * Compute the RZ rotation angle: (s_gamma * variance * x) mod 2π
                * Compute the RX rotation angle: (s_alpha * variance * x) mod 2π
                * Apply RZ first followed by RX.

        After encoding, apply an entanglement block:
          - If l mod 4 == 0: Apply full all-to-all connectivity using CNOT gates between every pair of qubits.
          - Otherwise: Apply a composite entanglement block comprising:
                1. Nearest-neighbor ring connectivity (with periodic boundaries),
                2. Long-range connections (connecting qubits separated by n_qubits/2), and
                3. Star connectivity (using qubit 0 as the hub).

        Args:
            x (np.ndarray): An 80-dimensional input feature vector (PCA-reduced features).
        """
        for layer in range(self.num_layers):
            # Data encoding for each qubit using the sliding window: feature index = (3*layer + j) mod 80
            for j in range(self.n_qubits):
                feature_idx: int = (3 * layer + j) % self.input_dim
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # Compute rotation angles with modulo 2π wrapping
                angle_rx: float = np.mod(self.s_alpha * variance * feature_value, 2 * np.pi)

                if layer % 2 == 0:
                    # Even layer: apply RY then RX
                    angle_ry: float = np.mod(self.s_beta * variance * feature_value, 2 * np.pi)
                    qml.RY(phi=angle_ry, wires=[j])
                    qml.RX(phi=angle_rx, wires=[j])
                else:
                    # Odd layer: apply RZ then RX
                    angle_rz: float = np.mod(self.s_gamma * variance * feature_value, 2 * np.pi)
                    qml.RZ(phi=angle_rz, wires=[j])
                    qml.RX(phi=angle_rx, wires=[j])

            # Entanglement block
            if layer % 4 == 0:
                # Full all-to-all connectivity: CNOT between every pair of distinct qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring with periodic boundaries
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])

                # 2. Long-range connections: connect qubit i with qubit (i + n_qubits/2) mod n_qubits
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = (i + half) % self.n_qubits
                    qml.CNOT(wires=[i, target])

                # 3. Star connectivity: using qubit 0 as the hub
                for i in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, i])
