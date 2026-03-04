import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class UniformInterleavedTwoLayerMapWithSimplifiedEntanglement(BaseFeatureMap):
    """Uniform Interleaved Two-Layer Map with Simplified Entanglement.
    
    This feature map encodes an 80-dimensional normalized input into a 10-qubit quantum circuit using
    a uniform interleaving strategy. For each qubit q (q = 0,...,9), the features are drawn from the indices
    {q, q+10, q+20, ..., q+70} ensuring balanced data representation across the qubits.
    
    On each qubit, the data encoding is performed in two sequential stages:
      1. A fixed Rₓ rotation is applied with an angle of π/6 to establish a consistent phase offset.
      2. An R_y rotation is applied with an angle equal to π multiplied by the corresponding feature value.
    
    After this initial encoding layer, a two-tier entanglement stage is executed:
      - A first layer of CNOT gates (offset = 1) couples adjacent qubits for short-range correlations.
      - A second layer of CNOT gates (offset = 2) couples qubits two apart to capture medium-range interactions.
    
    Finally, the same encoding sequence is re-applied to the qubits (data re-uploading) to reinforce the
    feature embedding, thereby enriching the circuit’s Fourier spectrum.
    
    Note: An alternative fixed scaling factor (e.g. π/4) could be experimented with for the R_y rotations
    to further optimize expressive power without compromising the linear encoding.
    
    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        fixed_rx_angle (float): Fixed rotation angle for the RX gate (default is π/6).
        ry_scaling (float): Scaling factor for the RY rotations (default is π).
    """

    def __init__(self, n_qubits: int = 10, fixed_rx_angle: float = np.pi/6, ry_scaling: float = np.pi) -> None:
        """Initialize the Uniform Interleaved Two-Layer Map with Simplified Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            fixed_rx_angle (float, optional): Fixed angle for RX rotations (in radians). Defaults to π/6.
            ry_scaling (float, optional): Scaling factor for RY rotations (in radians). Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.fixed_rx_angle = fixed_rx_angle
        self.ry_scaling = ry_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Interleaved Two-Layer Map with Simplified Entanglement.
        
        The input x is an 80-dimensional NumPy array (normalized to [0, 1]). The features are uniformly interleaved so
        that each qubit q receives features from indices {q, q+10, q+20, ..., q+70}.
        
        For each qubit, the following operations are applied in sequence:
          1. A fixed RX rotation with angle π/6.
          2. An RY rotation with angle = π multiplied by the corresponding feature value.
        
        After the initial encoding, a two-tier entanglement stage is executed:
          - First, a layer of CNOT gates with offset 1 couples each qubit with its immediate neighbor.
          - Next, a layer of CNOT gates with offset 2 couples each qubit with the qubit two positions away.
        
        Finally, the encoding layer is re-applied to re-upload the data and enrich the state representation.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            for j in range(8):
                feature_index = q + self.n_qubits * j  # Interleaved mapping: indices q, q+10, ..., q+70
                # Apply fixed RX rotation
                qml.RX(phi=self.fixed_rx_angle, wires=[q])
                # Apply RY rotation with angle scaled by π
                qml.RY(phi=self.ry_scaling * x[feature_index], wires=[q])
        
        # Entanglement Stage
        # First tier: CNOT gates with offset 1 (adjacent qubits)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Second tier: CNOT gates with offset 2 (qubits two apart)
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            for j in range(8):
                feature_index = q + self.n_qubits * j
                qml.RX(phi=self.fixed_rx_angle, wires=[q])
                qml.RY(phi=self.ry_scaling * x[feature_index], wires=[q])
