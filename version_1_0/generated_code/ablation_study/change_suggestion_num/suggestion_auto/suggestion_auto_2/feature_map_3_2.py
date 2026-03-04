import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# This implementation realizes the "Overlapping Subspace Encoding with Hybrid Local-Global Entanglement" feature map.
# It performs a two-layer encoding of an 80-dimensional input, followed by a hybrid entanglement procedure.


class OverlappingSubspaceEncodingFeatureMap(BaseFeatureMap):
    """Overlapping Subspace Encoding with Hybrid Local-Global Entanglement feature map.
    
    The encoding consists of two layers:
      1. First layer: The input 80 features are evenly divided among the qubits (e.g. for 10 qubits, each gets 8 features).
         For each qubit, 8 rotation gates are applied using a fixed cyclic pattern (pattern A) with rotation angles computed
         as π·x.
      2. Second layer: Overlapping windows of 16 features (with a stride of 8) are used for additional rotations.
         For each qubit, a window of 16 features is extracted (using modulo wrap-around to handle boundary cases), and the
         window is partitioned into 8 pairs. The average of each pair is computed and scaled by a normalization factor
         before being used to set the rotation angle (π multiplied by the normalized average). The rotation axes in this
         layer follow a modified cyclic order (pattern B) to ensure a distinct encoding.
    
    After the encoding, a hybrid entanglement procedure is applied:
      - Local entanglement: Nearest-neighbor entanglement using a ring of CZ and CNOT gates with a fixed alternating
        pattern based on qubit indices.
      - Global entanglement: A complete graph of CZ gates across all qubits.
    
    This feature map is designed to work independently of the number of qubits, and it is intended to be executed
    on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, norm_factor: float = 0.5) -> None:
        """Initialize the Overlapping Subspace Encoding feature map.
        
        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this feature map).
            norm_factor (float, optional): Normalization factor applied in the overlapping encoding layer. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80  # The feature vector has 80 elements
        
        # Define cyclic rotation patterns for encoding layers:
        # Pattern A for the first layer (e.g., [Rx, Ry, Rz, Rx, Ry, Rz, Rx, Ry])
        self.pattern_a = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        # Pattern B for the second (overlapping) layer (e.g., starting with Ry instead of Rx)
        self.pattern_b = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        
        self.norm_factor: float = norm_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping Subspace Encoding with Hybrid Local-Global Entanglement feature map.
        
        The circuit construction proceeds as follows:
          1. First Encoding Layer:
             - The 80 input features are partitioned evenly among the qubits, where each qubit receives 8 features.
             - For each qubit, 8 rotations are applied using the rotation axes defined in pattern A and rotation angles computed
               as π multiplied by the corresponding feature value.
          
          2. Second Encoding Layer (Overlapping Subspace Encoding):
             - For each qubit, an overlapping window of 16 features is extracted from the input vector.
               The window starts at index = qubit*8 and wraps around using modulo arithmetic.
             - The 16 features are grouped into 8 pairs. For each pair, the average is computed and scaled by the
               normalization factor, and then multiplied by π to set the rotation angle.
             - The rotation axes used for these gates are defined by pattern B, ensuring a modified cyclic order relative to
               the first layer.
          
          3. Hybrid Local-Global Entanglement:
             - Local entanglement: Nearest-neighbor entanglement is introduced by applying a ring of gates that alternate
               between CZ and CNOT, based on the index of the qubit pair.
             - Global entanglement: Finally, a complete graph of CZ gates is applied across all qubits to mix the
               quantum state globally.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, got {x.shape[0]}")
        
        # --- First Encoding Layer ---
        # Evenly partition the 80 features: each of the n_qubits receives 8 features.
        for qubit in range(self.n_qubits):
            for r in range(8):
                feature_index = qubit * 8 + r
                angle = np.pi * x[feature_index]
                # Apply the rotation from pattern A
                self.pattern_a[r](phi=angle, wires=[qubit])
        
        # --- Second Encoding Layer: Overlapping Subspace Encoding ---
        # For each qubit, extract an overlapping window of 16 features (with stride 8) using modulo wrap-around.
        # Then, form 8 pairs from the window. Each pair's average (scaled by the normalization factor) sets the rotation angle.
        for qubit in range(self.n_qubits):
            window_start = qubit * 8
            window_features = [x[(window_start + j) % self.total_features] for j in range(16)]
            for r in range(8):
                # Compute the average of each consecutive pair in the window
                avg_feature = (window_features[2 * r] + window_features[2 * r + 1]) / 2.0
                angle = np.pi * self.norm_factor * avg_feature
                # Apply the rotation from pattern B
                self.pattern_b[r](phi=angle, wires=[qubit])
        
        # --- Hybrid Local Entanglement Layer ---
        # Apply nearest-neighbor entanglement using a ring of alternating CZ and CNOT gates.
        for i in range(self.n_qubits - 1):
            if i % 2 == 0:
                qml.CZ(wires=[i, i + 1])
            else:
                qml.CNOT(wires=[i, i + 1])
        # Close the ring by connecting the last qubit with the first
        if (self.n_qubits - 1) % 2 == 0:
            qml.CZ(wires=[self.n_qubits - 1, 0])
        else:
            qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # --- Global Entanglement Layer ---
        # Apply a complete graph of CZ gates over all qubits to establish global correlations.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
