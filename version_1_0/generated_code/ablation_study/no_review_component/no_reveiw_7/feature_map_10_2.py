import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SingleStageDualAxisEmbeddingWithOptimizedRingConsolidationFeatureMap(BaseFeatureMap):
    """Single-Stage Dual-Axis Embedding with Optimized Ring Consolidation feature map.
    
    This feature map encodes an 80-dimensional input into a 10-qubit circuit using two fixed, pre-normalized
    projection matrices F^(1) and F^(2). The circuit proceeds as follows:
      1. Apply Hadamard gates on all qubits to create a uniform superposition.
      2. Use the first projection matrix F^(1) to calculate rotation angles for R_z gates and apply them.
      3. Execute a ring entanglement layer (U_ring1) by applying cyclic Controlled-Z (CZ) gates between adjacent qubits.
      4. Use the second projection matrix F^(2) to compute rotation angles for R_y gates and apply them.
      5. Apply a final ring entanglement layer (U_ring2) identical to U_ring1 for further consolidation.
    
    The fixed projection matrices are pre-normalized and non-trainable, ensuring the encoding is deterministic.
    This design is robust to noise and aims to leverage local entanglement via ring structures to better capture
    correlations in the input data.
    
    Note: Although the design is independent of the number of qubits, this implementation is intended to run
    on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int): Number of qubits (expected to be 10 in this implementation).
            rotation_scale (float, optional): Scaling factor for rotation angles (default is 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80  # Dimension of the input feature vector
        
        # Generate the fixed projection matrix F^(1) for R_z rotations
        # F^(1) is of shape (n_qubits, input_dim) with orthonormal rows
        rng1 = np.random.RandomState(300)
        A1 = rng1.randn(self.input_dim, self.n_qubits)  # Shape: (80, n_qubits)
        Q1, _ = np.linalg.qr(A1)  # Q1 shape: (80, n_qubits)
        self.F1: np.ndarray = Q1.T  # Shape: (n_qubits, 80)
        
        # Generate the fixed projection matrix F^(2) for R_y rotations
        rng2 = np.random.RandomState(301)
        A2 = rng2.randn(self.input_dim, self.n_qubits)  # Shape: (80, n_qubits)
        Q2, _ = np.linalg.qr(A2)  # Q2 shape: (80, n_qubits)
        self.F2: np.ndarray = Q2.T  # Shape: (n_qubits, 80)
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Single-Stage Dual-Axis Embedding with Optimized Ring Consolidation feature map.
        
        The circuit performs the following operations:
          1. Applies Hadamard gates to all qubits to initialize a uniform superposition.
          2. Applies R_z rotations on each qubit using angles computed as:
                angle_z = rotation_scale * (F^(1)[j] · x)
          3. Executes the first ring entanglement layer (U_ring1) using cyclic CZ gates between adjacent qubits.
          4. Applies R_y rotations on each qubit using angles computed as:
                angle_y = rotation_scale * (F^(2)[j] · x)
          5. Executes the final ring entanglement layer (U_ring2) identical to U_ring1.
        
        Args:
            x (np.ndarray): Input data vector with shape (80,) where each value is in [0.0, 1.0].
        """
        
        # Validate input dimension
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have {self.input_dim} features, but got {x.shape[0]}.")
        
        # Step 1: Initialize qubits with Hadamard gates to create a uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply R_z rotations using projection matrix F^(1)
        for qubit in range(self.n_qubits):
            angle_z: float = self.rotation_scale * np.dot(self.F1[qubit, :], x)
            qml.RZ(phi=angle_z, wires=[qubit])
        
        # Step 3: First ring entanglement layer (U_ring1) using cyclic CZ gates
        for qubit in range(self.n_qubits):
            neighbor: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
        
        # Step 4: Apply R_y rotations using projection matrix F^(2)
        for qubit in range(self.n_qubits):
            angle_y: float = self.rotation_scale * np.dot(self.F2[qubit, :], x)
            qml.RY(phi=angle_y, wires=[qubit])
        
        # Step 5: Final ring entanglement layer (U_ring2) using cyclic CZ gates
        for qubit in range(self.n_qubits):
            neighbor: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
