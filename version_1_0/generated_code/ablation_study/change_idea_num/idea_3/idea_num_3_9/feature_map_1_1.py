import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class LayeredRotationEntanglementFeatureMap(BaseFeatureMap):
    """Layered Rotation-Entanglement Feature Map.
    
    This feature map partitions an 80-dimensional input into groups of 8 features per qubit.
    Each qubit (for a total of n_qubits) is encoded as follows:
      - First, a single RY rotation is applied with angle = π * (first feature).
      - Then, for the remaining 7 features a fixed RX rotation (with angle π/4) is applied
        immediately followed by an RY rotation with angle = π * (corresponding feature).
    After encoding all qubits in the first layer, a circular entanglement layer is applied using
    CNOT gates connecting each qubit to its neighboring qubit in a ring topology. A second encoding
    layer identical to the first one is then applied to reinforce the local and global feature structures.
    
    The circuit constructed represents a quantum feature map used in QSVM kernels.
    
    Attributes:
        n_qubits (int): Number of qubits for encoding.
        rx_fixed_angle (float): Fixed rotation angle for RX gates (default π/4).
        rotation_scaling (float): Scaling factor for the input features (default π).
    """

    def __init__(self, n_qubits: int = 10, rx_fixed_angle: float = np.pi/4) -> None:
        """Initialize the Layered Rotation-Entanglement Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rx_fixed_angle (float, optional): Fixed angle for RX rotations. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rx_fixed_angle = rx_fixed_angle
        self.rotation_scaling = np.pi  # All rotations use an angle = π times the input feature value

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit implementing the feature map.
        
        The input x is an 80-dimensional numpy array (from PCA reduced MNIST data). This method
        partitions x evenly among the qubits (i.e., each qubit receives 8 features) and performs a two-layer
        encoding with interleaved RX and RY rotations and a circular entanglement layer in between.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Ensure that the input feature vector is compatible with the number of qubits
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        group_size = 8  # Number of features per qubit

        # First Encoding Layer
        for q in range(self.n_qubits):
            offset = q * group_size
            # Apply initial RY rotation with angle = π * first feature
            angle_ry = self.rotation_scaling * x[offset]
            qml.RY(phi=angle_ry, wires=[q])

            # Apply alternating RX and RY rotations for the remaining features
            for i in range(1, group_size):
                # Fixed RX rotation with a constant angle of π/4
                qml.RX(phi=self.rx_fixed_angle, wires=[q])
                # RY rotation with angle = π * corresponding input feature
                angle_feature = self.rotation_scaling * x[offset + i]
                qml.RY(phi=angle_feature, wires=[q])

        # Circular Entanglement Layer using CNOT gates in a ring topology
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Second Encoding Layer (identical to the first encoding layer)
        for q in range(self.n_qubits):
            offset = q * group_size
            # Apply initial RY rotation
            angle_ry = self.rotation_scaling * x[offset]
            qml.RY(phi=angle_ry, wires=[q])

            # Apply alternating RX and RY rotations for the remaining features again
            for i in range(1, group_size):
                qml.RX(phi=self.rx_fixed_angle, wires=[q])
                angle_feature = self.rotation_scaling * x[offset + i]
                qml.RY(phi=angle_feature, wires=[q])
