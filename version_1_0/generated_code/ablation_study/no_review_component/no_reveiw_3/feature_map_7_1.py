import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HadamardEnhancedModularOverlapMap(BaseFeatureMap):
    """
    Hadamard-Enhanced Modular Overlap Map feature map.
    
    In this feature map, the circuit begins by applying a Hadamard gate on all qubits to prepare an equal
    superposition state. The 80-dimensional PCA-reduced input (assumed to be normalized) is partitioned using
    a cyclic modular overlapping scheme: each qubit is allocated 8 unique features and is further augmented
    with 2 overlapping features from its preceding neighbor and 2 from its succeeding neighbor (using cyclic
    indexing), resulting in 12 features per qubit. For each feature, an RY rotation with an angle of π*x is
    applied immediately followed by an RZ rotation with an angle of (π/2)*x, yielding a non-trainable linear mapping.
    
    This is followed by two entanglement layers:
      • A first entanglement layer that applies controlled-Z (CZ) gates between adjacent qubits (with cyclic
        connectivity).
      • A second entanglement layer that applies controlled-phase (CP) gates linking qubits that are two positions
        apart, with a fixed phase of π/8.
    
    Hyperparameters:
        ry_scale (float): Scaling factor for RY rotations. Defaults to π.
        rz_scale (float): Scaling factor for RZ rotations. Defaults to π/2.
        cp_phase (float): Phase angle for the controlled-phase gates linking qubits two apart. Defaults to π/8.
        unique_count (int): Number of unique features allocated per qubit. Defaults to 8.
        overlap_count (int): Number of overlapping features taken from each neighboring qubit. Defaults to 2.
    
    Note:
        - The input vector x must have a length equal to n_qubits * unique_count (e.g., 10*8 = 80 for a 10-qubit
          simulator).
        - The modular overlapping scheme uses cyclic indexing to incorporate features from adjacent qubits.
    """

    def __init__(self, n_qubits: int, ry_scale: float = np.pi, rz_scale: float = np.pi/2,
                 cp_phase: float = np.pi/8, unique_count: int = 8, overlap_count: int = 2) -> None:
        """Initialize the Hadamard-Enhanced Modular Overlap Map feature map.
        
        Args:
            n_qubits (int): Number of qubits; typically 10 for an 80-dimensional input.
            ry_scale (float, optional): Scaling factor for the RY rotation. Defaults to π.
            rz_scale (float, optional): Scaling factor for the RZ rotation. Defaults to π/2.
            cp_phase (float, optional): Phase angle for the controlled-phase gates. Defaults to π/8.
            unique_count (int, optional): Number of unique features allocated per qubit. Defaults to 8.
            overlap_count (int, optional): Number of overlapping features from each neighbor. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.ry_scale: float = ry_scale
        self.rz_scale: float = rz_scale
        self.cp_phase: float = cp_phase
        self.unique_count: int = unique_count
        self.overlap_count: int = overlap_count
        
        # The total number of primary features (without overlaps) should match the input dimension
        self.total_features: int = self.n_qubits * self.unique_count

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hadamard-Enhanced Modular Overlap Map.
        
        The circuit consists of the following stages:
          1. Hadamard Layer: Apply a Hadamard gate on all qubits to create an equal superposition state.
          2. Feature Encoding: For each qubit, derive a set of features by combining its primary block and
             overlapping features from its neighboring qubits (using cyclic indexing). For each feature, apply
             an RY rotation (angle = ry_scale * x_feature) immediately followed by an RZ rotation (angle = rz_scale * x_feature).
          3. First Entanglement Layer: Apply controlled-Z gates between each adjacent pair of qubits (cyclic
             connectivity, so the last qubit is adjacent to the first).
          4. Second Entanglement Layer: Apply controlled-phase gates (with phase cp_phase) linking qubits that are
             two positions apart (using cyclic indexing).
        
        Args:
            x (np.ndarray): Input feature vector of shape (total_features,), where total_features = n_qubits * unique_count
                            (e.g., 80 for 10 qubits with 8 unique features each).
        """
        
        # Validate the input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")
        
        # Stage 1: Apply Hadamard gate to all qubits to create a superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Stage 2: Feature Encoding with Modular Overlap
        # For each qubit, gather its primary features and overlapping features from neighboring qubits
        for qubit in range(self.n_qubits):
            # Primary block: features uniquely assigned to this qubit
            primary_indices = list(range(qubit * self.unique_count, qubit * self.unique_count + self.unique_count))
            
            # Overlapping features from the preceding neighbor (take the last 'overlap_count' features)
            preceding = (qubit - 1) % self.n_qubits
            preceding_indices = [preceding * self.unique_count + (self.unique_count - self.overlap_count + i) for i in range(self.overlap_count)]
            
            # Overlapping features from the succeeding neighbor (take the first 'overlap_count' features)
            succeeding = (qubit + 1) % self.n_qubits
            succeeding_indices = [succeeding * self.unique_count + i for i in range(self.overlap_count)]
            
            # Combine indices in the order: preceding overlaps, primary block, then succeeding overlaps
            feature_indices = preceding_indices + primary_indices + succeeding_indices
            
            # Apply rotations for each feature assigned to the current qubit
            for idx in feature_indices:
                # Apply RY rotation: angle = ry_scale * x[idx]
                qml.RY(phi=self.ry_scale * x[idx], wires=[qubit])
                # Apply RZ rotation: angle = rz_scale * x[idx]
                qml.RZ(phi=self.rz_scale * x[idx], wires=[qubit])
        
        # Stage 3: First Entanglement Layer
        # Apply controlled-Z gates between adjacent qubits (cyclic connectivity: last qubit connects to first)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Stage 4: Second Entanglement Layer
        # Apply controlled-phase gates between qubits that are two positions apart (cyclic connectivity)
        for qubit in range(self.n_qubits):
            target_qubit = (qubit + 2) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[qubit, target_qubit])
