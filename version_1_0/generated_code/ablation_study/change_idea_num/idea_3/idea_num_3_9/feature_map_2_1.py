import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class InterleavedTwoLayerMapWithExtendedNonLocalEntanglement(BaseFeatureMap):
    """Interleaved Two-Layer Map with Extended Non-Local Entanglement.
    
    This feature map redistributes an 80-dimensional input vector onto qubits using an interleaved mapping.
    For a 10-qubit system, qubit q (q = 0, …, 9) encodes features at indices {q, q+10, q+20, …, q+70}.
    For each qubit, the encoding begins with a fixed RX rotation of angle π/6, followed by an RY rotation with an angle
    computed as π times the corresponding input feature value. This sequence is applied across all 8 features per qubit.
    
    After the first encoding layer, the circuit applies a two-tiered entanglement scheme:
      1. A circular layer of CNOT gates connecting adjacent qubits (local correlations).
      2. A non-local layer of CNOT gates connecting each qubit with the qubit two positions away (global correlations).
    
    Finally, the same encoding layer is re-applied (data re-uploading) to reinforce the embedded information.
    All operations are non-trainable and linear, ensuring the feature map remains suitable for QSVM kernels.
    
    Attributes:
        n_qubits (int): Number of qubits for encoding. Default is 10.
        fixed_rx_angle (float): Fixed RX rotation angle applied before every RY rotation. Default is π/6.
        rotation_scaling (float): Scaling factor for the RY rotations (angle = π * feature_value). Default is π.
    """

    def __init__(self, n_qubits: int = 10, fixed_rx_angle: float = np.pi / 6, rotation_scaling: float = np.pi) -> None:
        """Initialize the Interleaved Two-Layer Map with Extended Non-Local Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            fixed_rx_angle (float, optional): Fixed angle for RX rotations (in radians). Defaults to π/6.
            rotation_scaling (float, optional): Scaling factor for RY rotations (in radians). Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.fixed_rx_angle = fixed_rx_angle
        self.rotation_scaling = rotation_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Two-Layer Map with Extended Non-Local Entanglement.
        
        The 80-dimensional input vector is interleaved so that each qubit encodes 8 features.
        For each qubit q, the features at indices {q, q+10, q+20, …, q+70} are used to perform the following:
          - Apply a fixed RX rotation of π/6.
          - Apply an RY rotation with angle = π multiplied by the input feature value.
        This sequence is executed for all 8 features per qubit in the first encoding layer.
        
        Entanglement is then applied in two tiers:
          1. A circular layer of CNOT gates where each qubit is entangled with its adjacent qubit.
          2. A secondary layer of CNOT gates where each qubit is entangled with the qubit two positions away.
        
        Finally, the same encoding layer is applied again as a data re-uploading mechanism.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,). Expected to be normalized, e.g., in [0, 1].
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            for j in range(8):
                feature_index = q + 10 * j  # Interleaved mapping
                # Apply fixed RX rotation
                qml.RX(phi=self.fixed_rx_angle, wires=[q])
                # Apply RY rotation with angle scaled by π
                angle = self.rotation_scaling * x[feature_index]
                qml.RY(phi=angle, wires=[q])
        
        # First Entanglement Layer: Circular CNOT gates (local correlations)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Second Entanglement Layer: Non-local CNOT gates (global correlations)
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Second Encoding Layer (Data Re-uploading): Repeat the same rotations
        for q in range(self.n_qubits):
            for j in range(8):
                feature_index = q + 10 * j  # Interleaved mapping
                qml.RX(phi=self.fixed_rx_angle, wires=[q])
                angle = self.rotation_scaling * x[feature_index]
                qml.RY(phi=angle, wires=[q])
