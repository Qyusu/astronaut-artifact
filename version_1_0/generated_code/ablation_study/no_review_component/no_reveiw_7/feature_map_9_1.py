import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CentralizedStarEnhancedDualAxisEmbeddingWithPreAndPostEntanglementFeatureMap(BaseFeatureMap):
    """Centralized Star-Enhanced Dual-Axis Embedding with Pre- and Post-Entanglement Feature Map.

    This feature map implements the following operations on a 10-qubit register:
      1. Apply Hadamard gates on each qubit to initialize an equal superposition.
      2. Apply R_z rotations computed via a fixed 10x80 projection matrix F^(1) with a normalization step.
      3. Execute a pre-entanglement star layer (U_star_pre) by connecting a designated central qubit (qubit 0) with all others using CZ gates.
      4. Apply R_y rotations computed via a fixed 10x80 projection matrix F^(2).
      5. Apply a ring-based entanglement layer (U_ring) using cyclic CZ gates between neighboring qubits.
      6. Apply terminal R_x rotations computed via a fixed 10x80 projection matrix F^(3).
      7. Execute a post-entanglement star layer (U_star_post) by reconnecting the central qubit with all others via CZ gates.

    The circuit is formally described as:

      Φ(x) = U_star_post [ (⊗_{j=1}^{10} R_x(2π (F^(3)_j · x))) · U_ring · (⊗_{j=1}^{10} R_y(2π (F^(2)_j · x))) · U_star_pre · (⊗_{j=1}^{10} R_z(2π (F^(1)_j · x)) · H^{⊗10}) ] |0⟩^{⊗10}

    where
      U_star_pre = U_star_post = ∏_{j=2}^{10} CZ_{0,j}  (with qubit 0 as the central hub, using 0-indexing),
      and U_ring = ∏_{j=0}^{9} CZ_{j, (j+1) mod 10}.

    Note: The input feature vector x is 80-dimensional and PCA-reduced. The projection matrices F^(1), F^(2), F^(3) are fixed and derived from orthogonal (QR) decompositions to ensure norm preservation.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """Initialize the feature map parameters.

        Args:
            n_qubits (int): Number of qubits (should be set to 10 for this design).
            rotation_scale (float, optional): Scaling factor for rotation angles (default is 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80  # The input x is an 80-dimensional vector
        
        # Initialize fixed projection matrices F^(1), F^(2), F^(3)
        # Each matrix is constructed by taking the first n_qubits rows of an orthogonal matrix
        # obtained from the QR decomposition of a random Gaussian matrix of size (input_dim x input_dim).
        rng1 = np.random.RandomState(42)
        rng2 = np.random.RandomState(43)
        rng3 = np.random.RandomState(44)
        Q1, _ = np.linalg.qr(rng1.randn(self.input_dim, self.input_dim))
        Q2, _ = np.linalg.qr(rng2.randn(self.input_dim, self.input_dim))
        Q3, _ = np.linalg.qr(rng3.randn(self.input_dim, self.input_dim))
        self.F1: np.ndarray = Q1[:self.n_qubits, :]  # Shape: (n_qubits, input_dim)
        self.F2: np.ndarray = Q2[:self.n_qubits, :]
        self.F3: np.ndarray = Q3[:self.n_qubits, :]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Centralized Star-Enhanced Dual-Axis Embedding with Pre- and Post-Entanglement feature map.
        
        The circuit applies the following sequence of operations:
          1. Hadamard gates on all qubits to prepare a uniform superposition.
          2. R_z rotations using projection F^(1) with angles: 2π · (F^(1)_j ⋅ x).
          3. Pre-entanglement star layer: CZ gates from the central qubit (0) to each other qubit.
          4. R_y rotations using projection F^(2) with angles: 2π · (F^(2)_j ⋅ x).
          5. Ring entanglement layer: CZ gates between each qubit and its neighbor (cyclic).
          6. R_x rotations using projection F^(3) with angles: 2π · (F^(3)_j ⋅ x).
          7. Post-entanglement star layer: CZ gates from the central qubit (0) to each other qubit.
        
        Args:
            x (np.ndarray): Input data, an 80-dimensional array.
        """
        
        # Validate input dimensions
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, but got {x.shape[0]}.")
        
        # Step 1: Apply Hadamard gates on all qubits to create uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply R_z rotations using the first projection matrix F^(1)
        for qubit in range(self.n_qubits):
            # Compute rotation angle with normalization implicitly captured by the orthogonal projection
            angle_z: float = self.rotation_scale * np.dot(self.F1[qubit, :], x)
            qml.RZ(phi=angle_z, wires=[qubit])
        
        # Step 3: Pre-entanglement star layer: central qubit (0) entangled with all others
        for qubit in range(1, self.n_qubits):
            qml.CZ(wires=[0, qubit])
        
        # Step 4: Apply R_y rotations using the second projection matrix F^(2)
        for qubit in range(self.n_qubits):
            angle_y: float = self.rotation_scale * np.dot(self.F2[qubit, :], x)
            qml.RY(phi=angle_y, wires=[qubit])
        
        # Step 5: Ring entanglement layer: CZ gates between each qubit and its cyclic neighbor
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Step 6: Apply terminal R_x rotations using the third projection matrix F^(3)
        for qubit in range(self.n_qubits):
            angle_x: float = self.rotation_scale * np.dot(self.F3[qubit, :], x)
            qml.RX(phi=angle_x, wires=[qubit])
        
        # Step 7: Post-entanglement star layer: reconnect central qubit (0) with all others
        for qubit in range(1, self.n_qubits):
            qml.CZ(wires=[0, qubit])
