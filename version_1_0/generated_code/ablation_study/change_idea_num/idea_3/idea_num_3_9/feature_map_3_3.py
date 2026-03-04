import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class HierarchicalWeightedMappingWithFusionEntanglement(BaseFeatureMap):
    """Hierarchical Weighted Mapping with Fusion Entanglement.

    This feature map encodes PCA-reduced 80-dimensional data into a 10-qubit quantum circuit by partitioning
    the features hierarchically into high-variance (HV) and low-variance (LV) groups. A weighted interleaving
    scheme (derived from variance ranking) is used to distribute the high-variance features across the qubits.
    For each qubit:
      - The high-variance sublayer applies R_y rotations with angles computed as (π * x + π/8).
      - The low-variance sublayer applies a fixed R_y rotation with an angle of π/6.
    
    After the encoding, a fusion entanglement stage is applied which consists of:
      1. A local circular layer of CNOT gates (connecting each qubit with its neighbor).
      2. A CZ layer with an offset of 2.
      3. A CZ layer with an offset of 4.
    
    Finally, the encoding is re-applied (data re-uploading) to reinforce the variance-weighted information in the state.

    By default, if no custom high-variance ordering is provided, the mapping for high-variance features is defined as:
        w_HV(q, j) = q + n_qubits * j, for j = 0,1,2,3
    which selects 4 features per qubit (using the first 40 features from the 80-dimensional input). The remaining
    features are assumed to be low-variance and are encoded via fixed rotations.

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        hv_scaling (float): Scaling factor for high-variance R_y rotations (default is π).
        hv_offset (float): Fixed offset added to high-variance rotations (default is π/8).
        lv_angle (float): Fixed rotation angle for low-variance encoding (default is π/6).
        local_cnot_offset (int): Offset for the local CNOT entanglement (default is 1).
        cz_offset1 (int): Offset for the first CZ entanglement layer (default is 2).
        cz_offset2 (int): Offset for the second CZ entanglement layer (default is 4).
        weight_order (list or None): Optional custom ordering for high-variance feature indices. If None,
                                     default interleaving is used.
    """

    def __init__(self, n_qubits: int = 10, hv_scaling: float = np.pi, hv_offset: float = np.pi/8,
                 lv_angle: float = np.pi/6, local_cnot_offset: int = 1, cz_offset1: int = 2, cz_offset2: int = 4,
                 weight_order: list = None) -> None:
        """Initialize the Hierarchical Weighted Mapping with Fusion Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            hv_scaling (float, optional): Scaling factor for high-variance R_y rotations. Defaults to π.
            hv_offset (float, optional): Offset added to high-variance rotation angles. Defaults to π/8.
            lv_angle (float, optional): Fixed rotation angle for low-variance encoding. Defaults to π/6.
            local_cnot_offset (int, optional): Offset for local CNOT entanglement (neighbors). Defaults to 1.
            cz_offset1 (int, optional): Offset for the first CZ entanglement layer. Defaults to 2.
            cz_offset2 (int, optional): Offset for the second CZ entanglement layer. Defaults to 4.
            weight_order (list, optional): Custom ordering for high-variance feature indices. If None, defaults to standard interleaving.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.hv_scaling = hv_scaling
        self.hv_offset = hv_offset
        self.lv_angle = lv_angle
        self.local_cnot_offset = local_cnot_offset
        self.cz_offset1 = cz_offset1
        self.cz_offset2 = cz_offset2
        self.weight_order = weight_order  # Expected to be a list of indices for HV features if provided

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Weighted Mapping with Fusion Entanglement.
        
        The input x is an 80-dimensional NumPy array (assumed to be normalized). The data is partitioned into
        high-variance and low-variance groups. For each qubit (q = 0 to n_qubits - 1):
          - High-variance features (HV): 4 features per qubit are selected via a weighted interleaving function
            w_HV(q, j) and encoded via R_y rotations with angles: (π * x + π/8).
          - Low-variance features (LV): 4 fixed R_y rotations with angle π/6 are applied.
        
        After the initial encoding, the circuit applies a fusion entanglement stage consisting of:
          1. A local circular layer of CNOT gates (offset = local_cnot_offset).
          2. A CZ layer with offset cz_offset1.
          3. A CZ layer with offset cz_offset2.
        
        Finally, the same encoding (data re-uploading) is repeated.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            # High-variance encoding: use 4 features per qubit
            for j in range(4):
                if self.weight_order is not None:
                    # Use custom weighted interleaving order if provided
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    # Default interleaving: selects indices 0 to 39 distributed among qubits
                    feature_index = q + self.n_qubits * j
                angle = self.hv_scaling * x[feature_index] + self.hv_offset
                qml.RY(phi=angle, wires=[q])
            # Low-variance encoding: apply fixed rotation for each low-variance feature slot (4 times)
            for _ in range(4):
                qml.RY(phi=self.lv_angle, wires=[q])
        
        # Fusion Entanglement Stage
        # Local entanglement: circular CNOT network
        for q in range(self.n_qubits):
            target = (q + self.local_cnot_offset) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # First global entanglement layer: CZ gates with offset cz_offset1
        for q in range(self.n_qubits):
            target = (q + self.cz_offset1) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Second global entanglement layer: CZ gates with offset cz_offset2
        for q in range(self.n_qubits):
            target = (q + self.cz_offset2) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Second Encoding Layer (Data Re-Uploading)
        for q in range(self.n_qubits):
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.hv_scaling * x[feature_index] + self.hv_offset
                qml.RY(phi=angle, wires=[q])
            for _ in range(4):
                qml.RY(phi=self.lv_angle, wires=[q])
