import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RyDominatedDualAxisMapWithOptimizedOffsets(BaseFeatureMap):
    """Ry-Dominated Dual-Axis Map with Optimized Offsets.

    This feature map encodes an 80-dimensional normalized input into a 10-qubit circuit using a dual-axis scheme
    that deliberately favors R_y rotations. The input is uniformly interleaved so that each qubit receives 8 features.
    On each qubit:
      - The first 6 features (j = 0 to 5) are encoded using R_y rotations with angles computed as
          angle = π * x + π/6,
      - The remaining 2 features (j = 6 to 7) are encoded using R_x rotations with angles computed as
          angle = π * x + π/8.
    
    After the initial encoding, a two-tier entanglement stage is applied:
      - Tier 1: Adjacent CNOT gates (offset = 1) to capture local correlations,
      - Tier 2: Next-nearest neighbor CNOT gates (offset = 2) to capture medium-range interactions.
    
    Instead of simply re-uploading the same encoding, a fixed cyclic permutation is applied in the re-uploading stage.
    Specifically, the second encoding uses a cyclic shift (w') of the feature indices across each qubit,
    thereby ensuring that each qubit experiences a distinct arrangement of features during re-uploading.
    This strategy enriches non-local correlations without increasing trainable complexity, enhancing kernel expressivity
    in QSVM classifiers while remaining fully compatible with NISQ devices.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        ry_scaling (float): Scaling factor for R_y rotations (default: π).
        ry_offset (float): Fixed offset for R_y rotations (default: π/6).
        rx_scaling (float): Scaling factor for R_x rotations (default: π).
        rx_offset (float): Fixed offset for R_x rotations (default: π/8).
        ent_offset1 (int): Offset for the first (adjacent) CNOT entanglement layer (default: 1).
        ent_offset2 (int): Offset for the second (next-nearest neighbor) CNOT entanglement layer (default: 2).
        weight_order (list or None): Optional custom mapping for the initial encoding stage. If None,
                                     the default mapping w(q,j) = q + n_qubits * j is used.
        cyclic_shift (int): Cyclic shift used in the re-uploading stage to implement the mapping w'(q,j) = q + n_qubits * ((j + cyclic_shift) mod 8). Default is 1.
    """

    def __init__(self, n_qubits: int = 10,
                 ry_scaling: float = np.pi, ry_offset: float = np.pi/6,
                 rx_scaling: float = np.pi, rx_offset: float = np.pi/8,
                 ent_offset1: int = 1, ent_offset2: int = 2,
                 weight_order: list = None, cyclic_shift: int = 1) -> None:
        """Initialize the Ry-Dominated Dual-Axis Map with Optimized Offsets.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            ry_scaling (float, optional): Scaling factor for R_y rotations. Defaults to π.
            ry_offset (float, optional): Offset for R_y rotations. Defaults to π/6.
            rx_scaling (float, optional): Scaling factor for R_x rotations. Defaults to π.
            rx_offset (float, optional): Offset for R_x rotations. Defaults to π/8.
            ent_offset1 (int, optional): Offset for the first CNOT layer. Defaults to 1.
            ent_offset2 (int, optional): Offset for the second CNOT layer. Defaults to 2.
            weight_order (list, optional): Custom ordering for initial encoding; if None defaults to uniform interleaving.
            cyclic_shift (int, optional): Cyclic shift for re-uploading stage. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.ry_scaling = ry_scaling
        self.ry_offset = ry_offset
        self.rx_scaling = rx_scaling
        self.rx_offset = rx_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.weight_order = weight_order  # For the first encoding stage; if None, use default mapping
        self.cyclic_shift = cyclic_shift  # For cyclic permutation in the re-uploading stage

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Ry-Dominated Dual-Axis Map with Optimized Offsets.

        The input x should be an 80-dimensional numpy array (normalized to [0,1]).
        Each qubit q (0 ≤ q < n_qubits) receives 8 features based on a uniform interleaving strategy:
            Default mapping: feature index = q + n_qubits * j, for j = 0,...,7.
        
        In the first encoding layer:
          - For j = 0 to 5: apply R_y rotation with angle = (π * x[feature_index] + π/6).
          - For j = 6 to 7: apply R_x rotation with angle = (π * x[feature_index] + π/8).
        
        Then, a two-tier entanglement stage is applied:
          - Tier 1: CNOT gates with offset = 1 (adjacent qubits).
          - Tier 2: CNOT gates with offset = 2 (next-nearest neighbors).
        
        In the re-uploading stage, the encoding is re-applied using a cyclic permutation of feature indices:
          For each qubit q and for each index j, the feature is selected as:
              feature_index = q + n_qubits * ((j + cyclic_shift) mod 8).
        The same rotation types and parameters are applied in this stage.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # First Encoding Layer
        for q in range(self.n_qubits):
            # Encode using R_y rotations for the first 6 features
            for j in range(6):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.ry_scaling * x[feature_index] + self.ry_offset
                qml.RY(phi=angle, wires=[q])
            # Encode using R_x rotations for the remaining 2 features
            for j in range(6, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rx_scaling * x[feature_index] + self.rx_offset
                qml.RX(phi=angle, wires=[q])

        # Entanglement Stage
        # Tier 1: CNOT gates with offset = 1 (adjacent qubits)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Tier 2: CNOT gates with offset = 2 (next-nearest neighbors)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Second Encoding Layer (Data Re-uploading with Cyclic Permutation)
        for q in range(self.n_qubits):
            # Re-upload R_y rotations for first 6 features with cyclic shift
            for j in range(6):
                # Reassign feature index with cyclic permutation: w'(q,j) = q + n_qubits * ((j + cyclic_shift) mod 8)
                feature_index = q + self.n_qubits * ((j + self.cyclic_shift) % 8)
                angle = self.ry_scaling * x[feature_index] + self.ry_offset
                qml.RY(phi=angle, wires=[q])
            # Re-upload R_x rotations for remaining 2 features with cyclic shift
            for j in range(6, 8):
                feature_index = q + self.n_qubits * ((j + self.cyclic_shift) % 8)
                angle = self.rx_scaling * x[feature_index] + self.rx_offset
                qml.RX(phi=angle, wires=[q])
