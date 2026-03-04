import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class DualAxisMixedOffsetFeatureMapWithGlobalCZEntanglement(BaseFeatureMap):
    """Dual-Axis Mixed Offset Feature Map with Global CZ Entanglement.
    
    This feature map implements an interleaved encoding of an 80-dimensional input vector onto 10 qubits.
    For each qubit q (q = 0, ..., 9), the corresponding features are selected via an interleaved mapping:
      x[q], x[q+10], x[q+20], ..., x[q+70].
    The 8 features per qubit are divided into two groups:
      - The first 4 features modulate R_y rotations with an angle of (π * (norm_factor * x) + π/12).
      - The remaining 4 features modulate R_x rotations with an angle of ((π/3) * (norm_factor * x) + π/12).
    Here, 'norm_factor' is a fixed scaling factor applied to the input to adjust the rotation angles
    (e.g., π/4 by default) for robustness.
    
    After the dual-axis encoding layer, a local entanglement step is performed using a circular layer of CNOT
    gates connecting each qubit with its adjacent neighbor. Then, a global entanglement layer is applied using
    controlled-Z (CZ) gates connecting each qubit with the qubit halfway around the ring (q+5 mod 10).
    Finally, the same dual-axis encoding is applied a second time as a data re-uploading mechanism.
    
    All operations are non-trainable and linear, ensuring the kernel structure remains strictly based on
    the input data.
    
    Attributes:
        n_qubits (int): Number of qubits for the circuit (default is 10).
        normalization_factor (float): Fixed scaling factor applied to input features (default is π/4).
        r_y_scaling (float): Scaling factor for R_y rotations (default is π).
        r_x_scaling (float): Scaling factor for R_x rotations (default is π/3).
        offset (float): Constant offset added to rotation angles (default is π/12).
    """

    def __init__(self, n_qubits: int = 10, normalization_factor: float = np.pi/4,
                 r_y_scaling: float = np.pi, r_x_scaling: float = np.pi/3, offset: float = np.pi/12) -> None:
        """Initialize the Dual-Axis Mixed Offset Feature Map with Global CZ Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            normalization_factor (float, optional): Scaling factor applied to each input feature. Defaults to π/4.
            r_y_scaling (float, optional): Scaling factor for R_y rotations. Defaults to π.
            r_x_scaling (float, optional): Scaling factor for R_x rotations. Defaults to π/3.
            offset (float, optional): Fixed offset added to the rotation angles. Defaults to π/12.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.normalization_factor = normalization_factor
        self.r_y_scaling = r_y_scaling
        self.r_x_scaling = r_x_scaling
        self.offset = offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Axis Mixed Offset Feature Map with Global CZ Entanglement.
        
        The 80-dimensional input vector is interleaved so that each qubit encodes 8 features as follows:
          - For j = 0, 1, 2, 3: Apply R_y rotation with angle = (r_y_scaling * (normalization_factor * x) + offset).
          - For j = 4, 5, 6, 7: Apply R_x rotation with angle = (r_x_scaling * (normalization_factor * x) + offset).
        The mapping uses the indices: feature_index = q + 10 * j, for each qubit q (0 <= q < n_qubits) and j in 0..7.
        After the encoding, a local entanglement layer is applied using adjacent CNOT gates,
        followed by a global entanglement layer using CZ gates connecting qubit q with qubit (q+5) mod n_qubits.
        The encoding is then repeated for data re-uploading.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,). Assumed to be normalized.
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # First Encoding Layer (Dual-Axis Encoding)
        for q in range(self.n_qubits):
            for j in range(8):
                feature_index = q + self.n_qubits * j
                # Scale the feature using the normalization factor
                scaled_feature = self.normalization_factor * x[feature_index]
                if j < 4:
                    # For first 4 features: apply R_y rotation with offset
                    angle = self.r_y_scaling * scaled_feature + self.offset
                    qml.RY(phi=angle, wires=[q])
                else:
                    # For last 4 features: apply R_x rotation with offset
                    angle = self.r_x_scaling * scaled_feature + self.offset
                    qml.RX(phi=angle, wires=[q])

        # Local Entanglement: Circular layer of CNOT gates connecting adjacent qubits
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Global Entanglement: CZ gates connecting each qubit to the qubit halfway around the ring
        for q in range(self.n_qubits):
            target = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, target])

        # Second Encoding Layer (Data Re-Uploading): Repeat the dual-axis encoding
        for q in range(self.n_qubits):
            for j in range(8):
                feature_index = q + self.n_qubits * j
                scaled_feature = self.normalization_factor * x[feature_index]
                if j < 4:
                    angle = self.r_y_scaling * scaled_feature + self.offset
                    qml.RY(phi=angle, wires=[q])
                else:
                    angle = self.r_x_scaling * scaled_feature + self.offset
                    qml.RX(phi=angle, wires=[q])
