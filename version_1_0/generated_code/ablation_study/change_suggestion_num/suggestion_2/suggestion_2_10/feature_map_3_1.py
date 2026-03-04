import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """Overlapping Sliding Window with Star Entanglement Map.

    This feature map encodes an 80-dimensional PCA-reduced feature vector into a quantum circuit on a 10-qubit simulator.
    The input is partitioned into overlapping segments via a sliding window mechanism: each layer encodes 10 features
    with a step size of 5 between successive layers, yielding 15 overlapping layers. In even-numbered layers, the
    qubits are rotated using RX and RY gates, while in odd-numbered layers, RX and RZ rotations are applied. The
    rotation angles are determined as linear functions of the input features scaled by pre-computed PCA variance factors
    and fixed scaling parameters (alpha, beta, gamma). 

    Following the rotations, a multi-tier entanglement block is applied:
      1. A ring of nearest-neighbor CNOT gates to capture local interactions.
      2. Long-range CNOT connections between qubits separated by roughly half the qubit count to foster mid-range correlations.
      3. A star entanglement scheme where a designated hub qubit (qubit 0) sequentially entangles with all other qubits,
         amplifying global correlations.

    This design leverages redundancy via overlapping windows to reinforce inter-feature correlations and mitigate noise
    on NISQ devices.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, variance_factors: np.ndarray = None) -> None:
        """Initialize the Overlapping Sliding Window with Star Entanglement Map.

        Args:
            n_qubits (int): Number of qubits. For the 80-dimensional input, n_qubits typically should be 10.
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation in even layers. Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation in odd layers. Defaults to 1.0.
            variance_factors (np.ndarray, optional): Array of PCA variance factors (length should be 80). 
                If None, an array of ones is used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

        # Define the sliding window parameters
        self.window_size: int = n_qubits   # each layer encodes n_qubits features (typically 10)
        self.step: int = 5                 # step size between layers

        # If no PCA variance factors are provided, default to an array of ones for an 80-dimensional input
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(80)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Overlapping Sliding Window with Star Entanglement Map.

        The 80-dimensional input is partitioned into overlapping layers using a sliding window with window size equal to the
        number of qubits (typically 10) and a step size of 5, resulting in 15 layers. For each layer l:
          - For each qubit j in the layer, the feature index is determined as s(l, j) = 5*l + j.
          - Even-numbered layers use RX followed by RY rotations, while odd-numbered layers use RX followed by RZ rotations.
            The rotation angles are computed as a linear function of the corresponding feature and its PCA variance factor.
          - Following the rotations, a three-tier entanglement block is applied:
              (i) A ring of nearest-neighbor CNOT gates.
             (ii) Long-range CNOT connections between qubits separated by half the qubit count.
            (iii) A star entanglement scheme where the first qubit acts as a hub, entangling with all others.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Calculate the number of sliding window layers
        num_layers: int = (x.shape[0] - self.window_size) // self.step + 1

        # Iterate over each overlapping layer
        for layer in range(num_layers):
            # Encode features for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute the feature index for the current layer and qubit
                feature_idx: int = self.step * layer + qubit
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # Compute and apply the RX rotation for the qubit
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=[qubit])

                # For even-numbered layers, follow RX with RY; for odd-numbered layers, use RZ
                if layer % 2 == 0:
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=[qubit])
                else:
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[qubit])

            # Multi-tier entanglement block
            # Tier 1: Nearest-neighbor entanglement using a ring of CNOT gates
            for i in range(self.n_qubits):
                next_wire: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_wire])

            # Tier 2: Long-range entanglement connecting qubits separated by roughly half the qubit count
            half: int = self.n_qubits // 2
            for i in range(half):
                target_wire: int = i + half
                qml.CNOT(wires=[i, target_wire])

            # Tier 3: Star entanglement: use qubit 0 as the hub entangling with all other qubits
            for i in range(1, self.n_qubits):
                qml.CNOT(wires=[0, i])
