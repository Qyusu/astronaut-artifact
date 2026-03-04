import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class HierarchicalInterleavedHybridFeatureMapWithTwoTierEntanglement(BaseFeatureMap):
    """Hierarchical Interleaved Hybrid Feature Map with Two-Tier Entanglement.
    
    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system by interleaving
    the features into two groups. For each qubit, the lower variance features (from indices q, q+10, q+20, q+30) 
    are encoded via data-dependent R_y rotations with an angle of π multiplied by the feature value, while
    the higher variance features (from indices q+40, q+50, q+60, q+70) are encoded using a fixed R_y rotation
    with an angle of π/6. This dual-layer encoding is performed twice, before and after a two-tier entanglement stage.
    
    The entanglement stage is composed of two parts:
      1. A local entanglement layer with a circular arrangement of adjacent CNOT gates (connecting qubit q with (q+1) mod N).
      2. A global entanglement layer using CZ gates with offsets specified by cz_offsets (default offsets of 3 and 7) to
         capture non-local correlations.
    
    Overall, the circuit
      1. Encodes the data in a hierarchical and interleaved fashion.
      2. Applies two tiers of entanglement to integrate both local and global feature correlations.
      3. Repeats the encoding (data re-uploading) to consolidate the hierarchical representation.
    
    The design uses only non-trainable, linear operations to preserve the input information for QSVM kernels.
    
    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        lower_rotation_scaling (float): Scaling factor for the data-encoded R_y rotations (default is π).
        fixed_rotation (float): Fixed rotation angle for high-variance features (default is π/6).
        cz_offsets (list): List of qubit offsets for non-local CZ gates (default is [3, 7]).
    """

    def __init__(self, n_qubits: int = 10, lower_rotation_scaling: float = np.pi, fixed_rotation: float = np.pi/6, cz_offsets: list = None) -> None:
        """Initialize the Hierarchical Interleaved Hybrid Feature Map with Two-Tier Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            lower_rotation_scaling (float, optional): Scaling factor for R_y rotations encoding lower-variance features. Defaults to π.
            fixed_rotation (float, optional): Fixed rotation angle for encoding higher-variance features. Defaults to π/6.
            cz_offsets (list, optional): List of offsets for CZ gates in the global entanglement layer. Defaults to [3, 7].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.lower_rotation_scaling = lower_rotation_scaling
        self.fixed_rotation = fixed_rotation
        self.cz_offsets = cz_offsets if cz_offsets is not None else [3, 7]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Interleaved Hybrid Feature Map with Two-Tier Entanglement.
        
        The 80-dimensional input vector is partitioned among the qubits as follows:
          - For qubit q (0 <= q < n_qubits):
              * Lower variance features L(q): indices {q, q+10, q+20, q+30} are encoded using R_y rotations with angle = π * x[index].
              * Higher variance features H(q): indices {q+40, q+50, q+60, q+70} are encoded using a fixed R_y rotation of angle π/6.
        
        The circuit consists of:
          1. An encoding layer applying the above rotations on each qubit.
          2. A two-tier entanglement stage:
             - A circular layer of CNOT gates connecting adjacent qubits.
             - A layer of CZ gates connecting each qubit to qubits (q+offset) mod n_qubits for each offset in cz_offsets.
          3. A second encoding layer (data re-uploading) repeating the same rotations.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,). The features are assumed to be normalized.
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            # Encode lower variance features with data-dependent R_y rotations
            for i in range(4):
                feature_index = q + self.n_qubits * i  # indices: q, q+10, q+20, q+30
                angle = self.lower_rotation_scaling * x[feature_index]
                qml.RY(phi=angle, wires=[q])
            # Encode higher variance features with fixed R_y rotations
            for i in range(4, 8):
                feature_index = q + self.n_qubits * i  # indices: q+40, q+50, q+60, q+70
                qml.RY(phi=self.fixed_rotation, wires=[q])
        
        # Entanglement Stage
        # Local entanglement: Circular arrangement of adjacent CNOT gates
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Global entanglement: Non-local CZ gates with specified offsets
        for q in range(self.n_qubits):
            for offset in self.cz_offsets:
                target = (q + offset) % self.n_qubits
                qml.CZ(wires=[q, target])
        
        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            # Lower variance features encoding
            for i in range(4):
                feature_index = q + self.n_qubits * i
                angle = self.lower_rotation_scaling * x[feature_index]
                qml.RY(phi=angle, wires=[q])
            # Higher variance features encoding
            for i in range(4, 8):
                feature_index = q + self.n_qubits * i
                qml.RY(phi=self.fixed_rotation, wires=[q])
