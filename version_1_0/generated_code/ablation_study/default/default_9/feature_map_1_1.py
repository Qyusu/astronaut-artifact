import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """Layered Block-Rotation with Ring Entanglement feature map.

    This feature map partitions an 80-dimensional input vector (obtained via PCA) into 10 non-overlapping groups,
    each of 8 features, corresponding to the 10 qubits. For each qubit, an alternating sequence of RY and RZ rotations
    is applied using the 8 features (4 pairs). The rotation angles are calculated as linear functions of the input features,
    scaled by fixed constants beta (for RY) and alpha (for RZ). Following the local rotations, a cyclic ring entanglement
    layer is applied using CNOT gates connecting each neighboring qubit and closing the ring by connecting the last qubit
    back to the first. This layered structure can be repeated several times (n_layers) to boost the expressivity of the encoded state.
    
    Note: The feature map assumes that the input vector has 80 elements, which corresponds to 10 qubits with 8 features each.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 1, alpha: float = np.pi, beta: float = np.pi) -> None:
        """Initialize the Layered Block-Rotation with Ring Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, 10 is expected. Default is 10.
            n_layers (int, optional): Number of repetitions (layers) of the rotation and entanglement block. Default is 1.
            alpha (float, optional): Scaling factor for RZ rotations. Default is pi.
            beta (float, optional): Scaling factor for RY rotations. Default is pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        The input data, an 80-dimensional vector, is partitioned into 10 groups (one for each qubit) with 8 features per group.
        For each qubit a block of 4 pairs of rotations is applied:
          - RY rotation with angle = beta * (feature) 
          - RZ rotation with angle = alpha * (feature)
        After the local rotations on all qubits, a cyclic ring entanglement is applied using CNOT gates connecting neighboring qubits.
        Multiple layers can be applied by repeating this procedure.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Verify the input vector length is consistent with the partitioning
        expected_length: int = self.n_qubits * 8
        if len(x) != expected_length:
            raise ValueError(f"Input vector must have {expected_length} elements, but got {len(x)}.")

        # Repeat the layer block as defined by n_layers
        for layer in range(self.n_layers):
            # Apply local rotations for each qubit using its assigned 8 features (4 pairs of rotations)
            for qubit in range(self.n_qubits):
                base_idx: int = 8 * qubit
                for j in range(4):
                    # Compute the rotation angles using the corresponding features
                    ry_angle: float = self.beta * x[base_idx + 2 * j]
                    rz_angle: float = self.alpha * x[base_idx + 2 * j + 1]
                    # Apply RY and RZ rotations on the current qubit
                    qml.RY(phi=ry_angle, wires=[qubit])
                    qml.RZ(phi=rz_angle, wires=[qubit])
            
            # Apply cyclic ring entanglement using CNOT gates
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            # Close the ring by entangling the last qubit with the first
            qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Note: Noise mitigation techniques and randomized measurement protocols are generally handled at the quantum
        # kernel estimation or hardware execution stage and are not embedded directly within the circuit construction.
