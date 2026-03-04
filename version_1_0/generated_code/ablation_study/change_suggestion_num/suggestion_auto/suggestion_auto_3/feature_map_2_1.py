import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Interleaved Overlap Rotation and Entanglement Map Feature Map.

    This feature map maps an 80-dimensional PCA-reduced MNIST input onto 10 qubits by assigning
    each qubit an overlapping window of 8 features. For example, qubit 1 encodes features 1–8 and
    qubit 2 encodes features 7–14, so that important boundary features are redundantly represented.
    In each of L layers (default L = 3), each qubit is sequentially rotated by an RX gate with an
    angle of (π/4)*x, followed by an RY gate with an angle of π*x and an RZ gate with an angle of
    (π/2)*x for every feature x in its designated window. Immediately after these rotations, an
    entanglement layer is applied that alternates between a nearest-neighbor ring configuration and
    a long-range pattern (connecting qubits offset by three indices) via controlled‑Z gates.

    This non-trainable, linear architecture is particularly well-suited for NISQ devices when used
    with robust PCA feature reduction methods.
    """

    def __init__(self, n_qubits: int, reps: int = 3) -> None:
        """Initialize the Interleaved Overlap Rotation and Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. This implementation is designed for 10 qubits.
            reps (int, optional): Number of layers (repetitions) in the feature map. Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        
        # Define window parameters for mapping features onto qubits
        self.window_size: int = 8
        self.overlap: int = 2  # For example, qubit1: features 1-8, qubit2: features 7-14 -> overlap of 2 features
        
        # Precompute the window indices (start, end) for each qubit based on the overlap.
        # Note: This mapping will use features from index 0 up to index (n_qubits-1)*(window_size - overlap) + window_size.
        # For 10 qubits, the last window is from index 54 to 62, so features beyond index 61 are ignored.
        self.qubit_feature_indices = []
        for j in range(n_qubits):
            start = j * (self.window_size - self.overlap)
            end = start + self.window_size
            self.qubit_feature_indices.append((start, end))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.

        The 80-dimensional input is encoded onto the qubits using overlapping windows of features.
        For each qubit, the assigned features are used to perform sequential rotations:
            - RX with angle (π/4)*x
            - RY with angle π*x
            - RZ with angle (π/2)*x
        After the rotations on all qubits in a layer, an entanglement layer is applied.
        The entanglement pattern alternates between a nearest-neighbor ring and a long-range (offset by 3)
        configuration using controlled‑Z gates.

        Args:
            x (np.ndarray): Input data; expected shape is (80,).
        """
        # Rotation angle factors
        factor_rx = np.pi / 4
        factor_ry = np.pi
        factor_rz = np.pi / 2

        # Apply L layers of rotations and entanglement
        for layer in range(self.reps):
            # For each qubit, apply rotation gates based on its assigned overlapping window
            for qubit in range(self.n_qubits):
                start, end = self.qubit_feature_indices[qubit]
                # Ensure we do not exceed the available feature dimension
                window_end = min(end, len(x))
                for idx in range(start, window_end):
                    angle = x[idx]
                    # Apply rotations in the order: RX, then RY, then RZ
                    qml.RX(phi=factor_rx * angle, wires=[qubit])
                    qml.RY(phi=factor_ry * angle, wires=[qubit])
                    qml.RZ(phi=factor_rz * angle, wires=[qubit])
            
            # Apply entanglement layer; alternate between two patterns based on the layer index
            layer_number = layer + 1  # 1-indexed layer count for clarity
            if layer_number % 2 == 1:
                # Odd layer: nearest-neighbor ring configuration
                for i in range(self.n_qubits - 1):
                    qml.CZ(wires=[i, i + 1])
                # Close the ring
                qml.CZ(wires=[self.n_qubits - 1, 0])
            else:
                # Even layer: long-range entanglement with offset of 3
                for i in range(self.n_qubits):
                    target = (i + 3) % self.n_qubits
                    # To avoid duplicate application of CZ, apply only for i < target
                    if i < target:
                        qml.CZ(wires=[i, target])
