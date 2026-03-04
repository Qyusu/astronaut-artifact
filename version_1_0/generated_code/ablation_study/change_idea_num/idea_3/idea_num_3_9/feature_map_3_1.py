import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class WeightedInterleavedTwoLayerMapWithEnhancedEntanglement(BaseFeatureMap):
    """Weighted Interleaved Two-Layer Map with Enhanced Entanglement.

    This feature map implements a weighted interleaving scheme to distribute an 80-dimensional input
    (obtained via PCA) onto a 10-qubit system. Each qubit is assigned 8 features based on a weighted
    interleaving function w(q, j). By default, if no custom ordering is provided, the mapping is defined as:
        w(q, j) = q + n_qubits * j
    for q = 0,...,9 and j = 0,...,7, ensuring all features are used.

    For each qubit, the encoding consists of a fixed Rₓ rotation with angle π/8 followed by an R_y
    rotation with angle π multiplied by the corresponding normalized feature value, preserving linearity
    and periodicity. The circuit then applies a composite entanglement stage composed of three layers of
    CNOT gates with offsets 1, 2, and 4, capturing local, medium-range, and global interactions, respectively.
    Finally, the encoding layer is repeated (data re-uploading) to reinforce the weighted and periodic
    properties in the final state.

    Attributes:
        n_qubits (int): Number of qubits for the circuit (default is 10).
        fixed_rx_angle (float): Fixed rotation angle for RX rotations (default is π/8).
        ry_scaling (float): Scaling factor for RY rotations (default is π).
        entanglement_offsets (list): List of offsets for the CNOT-based entanglement layers (default is [1, 2, 4]).
        weight_order (array-like or None): Optional array of indices defining a weighted interleaving order for the features.
                                           If None, the default mapping w(q, j) = q + n_qubits * j is used.
    """

    def __init__(self, n_qubits: int = 10, fixed_rx_angle: float = np.pi/8, ry_scaling: float = np.pi,
                 entanglement_offsets: list = None, weight_order=None) -> None:
        """Initialize the Weighted Interleaved Two-Layer Map with Enhanced Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            fixed_rx_angle (float, optional): Fixed RX rotation angle (in radians) for each encoding step. Defaults to π/8.
            ry_scaling (float, optional): Scaling factor for RY rotations (in radians). Defaults to π.
            entanglement_offsets (list, optional): List of qubit offsets for the CNOT entanglement layers. Defaults to [1, 2, 4].
            weight_order (array-like, optional): Custom weighted interleaving order for feature indices. If None, defaults to standard interleaving.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.fixed_rx_angle = fixed_rx_angle
        self.ry_scaling = ry_scaling
        self.entanglement_offsets = entanglement_offsets if entanglement_offsets is not None else [1, 2, 4]
        self.weight_order = weight_order  # If None, use default interleaving: index = q + n_qubits * j

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Weighted Interleaved Two-Layer Map with Enhanced Entanglement.
        
        The 80-dimensional input vector x is assumed to be normalized. The feature vector is distributed among
        the qubits via a weighted interleaving function w(q, j) such that each qubit q receives 8 features:
            For j = 0, ..., 7:
                - Apply a fixed RX rotation with angle π/8.
                - Apply an RY rotation with angle = π * x[w(q, j)].
        Following the encoding, a composite entanglement stage is applied with three sets of CNOT gates corresponding
        to offsets 1, 2, and 4. A second encoding layer identical to the first one is then applied (data re-uploading).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # First Encoding Layer
        for q in range(self.n_qubits):
            for j in range(8):
                # Determine the feature index using the weighted interleaving function
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j

                # Apply fixed RX rotation
                qml.RX(phi=self.fixed_rx_angle, wires=[q])
                # Apply RY rotation with angle scaled by π
                qml.RY(phi=self.ry_scaling * x[feature_index], wires=[q])

        # Composite Entanglement Stage: Apply multiple layers of CNOT gates with different offsets
        for offset in self.entanglement_offsets:
            for q in range(self.n_qubits):
                target = (q + offset) % self.n_qubits
                qml.CNOT(wires=[q, target])

        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            for j in range(8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j

                qml.RX(phi=self.fixed_rx_angle, wires=[q])
                qml.RY(phi=self.ry_scaling * x[feature_index], wires=[q])
