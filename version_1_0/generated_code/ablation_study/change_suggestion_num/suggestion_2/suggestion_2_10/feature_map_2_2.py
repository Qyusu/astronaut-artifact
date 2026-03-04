import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Cyclic Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced MNIST feature vector into a quantum circuit on a 10-qubit simulator.
    The 80 features are divided into cyclic layers (8 layers with 10 features each).

    In the encoding step, even-numbered layers apply an RX rotation followed by an RY rotation, while odd-numbered layers
    apply an RX rotation followed by an RZ rotation. The rotation angles are scaled by fixed PCA variance factors
    (provided via the 'variance_factors' parameter) and fixed scaling parameters: alpha, beta, and gamma. 

    Note on operator ordering: Although the written circuit applies gates in the order they appear,
    due to the standard right-to-left operator application, the effective operation in even layers is R_y followed by R_x
    (and in odd layers R_z followed by R_x).

    After the feature rotations in each layer, an entanglement block is applied. This block begins with a ring of
    nearest-neighbor CZ gates to establish local entanglement, and is further enhanced by additional long-range
    CZ connections (here, connecting qubits separated by half the total number of qubits) that reflect pre-computed
    classical correlation metrics.

    The overall circuit is fixed, non-trainable, and designed for noise mitigation on NISQ devices.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, variance_factors: np.ndarray = None) -> None:
        """Initialize the Enhanced Cyclic Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For the 80-dimensional input, n_qubits should divide 80 (typically 10).
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation in even layers. Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation in odd layers. Defaults to 1.0.
            variance_factors (np.ndarray, optional): Array of PCA variance factors (length should match the input dimension, e.g., 80).
                If None, an array of ones is used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

        # If no PCA variance factors are provided, default to an array of ones for an 80-dimensional input
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(80)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Cyclic Entanglement Feature Map.

        The 80-dimensional input is partitioned into cyclic layers, each containing n_qubits features.
        For each layer:
          - Even-numbered layers: apply RX followed by RY rotations on each qubit (effectively R_y o R_x).
          - Odd-numbered layers: apply RX followed by RZ rotations on each qubit (effectively R_z o R_x).

        After the local rotations in each layer, an entanglement block is applied consisting of:
          - A ring of nearest-neighbor CZ gates (local entanglement).
          - Additional long-range CZ connections (here, connecting qubits separated by half the total qubit count) 
            to capture global correlations.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Determine the number of layers from the input dimension and the number of qubits per layer
        num_layers: int = x.shape[0] // self.n_qubits

        for layer in range(num_layers):
            # Starting index for the current layer's features
            start_idx: int = layer * self.n_qubits
            
            # Apply feature rotations on each qubit using its corresponding feature and variance factor
            for qubit in range(self.n_qubits):
                feature_idx: int = start_idx + qubit
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # For both even and odd layers, RX is applied first
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=[qubit])

                if layer % 2 == 0:
                    # Even layer: apply RY after RX
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=[qubit])
                else:
                    # Odd layer: apply RZ after RX
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[qubit])

            # Apply the entanglement block for the current layer
            # 1. Nearest-neighbor entanglement: ring of CZ gates
            for i in range(self.n_qubits):
                next_wire: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_wire])

            # 2. Additional long-range CZ connections based on (simulated) classical correlation metrics
            # For a 10-qubit system, we connect qubits separated by half the total number (i.e., 5)
            half: int = self.n_qubits // 2
            for i in range(half):
                target_wire: int = (i + half) % self.n_qubits
                qml.CZ(wires=[i, target_wire])
