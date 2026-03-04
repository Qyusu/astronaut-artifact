import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CentralizedDualAxisEmbeddingWithHybridStarRingFinalizationFeatureMap(BaseFeatureMap):
    """Centralized Dual-Axis Embedding with Hybrid Star-Ring Finalization feature map.
    
    This feature map encodes an 80-dimensional input into a 10-qubit quantum circuit using three fixed, orthonormal
    projection matrices F^(1), F^(2), and F^(3). The circuit is constructed as follows:
      1. Apply Hadamard gates on all qubits to create a uniform superposition.
      2. Perform R_z rotations on each qubit using angles computed from F^(1) (pre-scaled by 2π) on the input data.
      3. Apply a pre-entanglement star layer (U_star_pre) where the central qubit (qubit 0) is entangled with all others via CZ gates.
      4. Execute R_y rotations on each qubit using angles from F^(2).
      5. Implement a ring entanglement layer (U_ring) by applying cyclic CZ gates between each qubit and its neighbor.
      6. Apply terminal R_x rotations on each qubit using angles computed from F^(3).
      7. Finalize with a post-entanglement star layer (U_star_post) that re-entangles the central qubit with all others.
    
    The fixed projection matrices are orthonormal (each row is normalized and mutually orthogonal), ensuring
    accurate scaling of the rotation angles within the 2π range. This design combines global and local entanglement
    to robustly encode the data while offering resilience on near-term noisy hardware.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int): Number of qubits (for this design, typically 10).
            rotation_scale (float, optional): Scaling factor for rotation angles (default is 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80  # Dimension of the input vector

        # Generate fixed projection matrices F^(1), F^(2), F^(3) of shape (n_qubits, input_dim)
        # Each matrix is constructed so that its rows are orthonormal.
        # To do this, we generate a random matrix of shape (input_dim, n_qubits) and use QR decomposition, then transpose.
        
        # Projection matrix F^(1) for R_z rotations
        rng1 = np.random.RandomState(200)
        A1 = rng1.randn(self.input_dim, self.n_qubits)  # shape (80, 10)
        Q1, _ = np.linalg.qr(A1)  # Q1 shape: (80, 10)
        self.F1: np.ndarray = Q1.T  # shape (10, 80), rows are orthonormal

        # Projection matrix F^(2) for R_y rotations
        rng2 = np.random.RandomState(201)
        A2 = rng2.randn(self.input_dim, self.n_qubits)  # shape (80, 10)
        Q2, _ = np.linalg.qr(A2)
        self.F2: np.ndarray = Q2.T  # shape (10, 80)

        # Projection matrix F^(3) for R_x rotations
        rng3 = np.random.RandomState(202)
        A3 = rng3.randn(self.input_dim, self.n_qubits)  # shape (80, 10)
        Q3, _ = np.linalg.qr(A3)
        self.F3: np.ndarray = Q3.T  # shape (10, 80)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Centralized Dual-Axis Embedding with Hybrid Star-Ring Finalization feature map.
        
        The circuit performs the following operations in order:
          1. Applies Hadamard gates to all qubits to create a uniform superposition.
          2. Applies R_z rotations on each qubit with angles computed as:
                angle_z = rotation_scale * (F^(1)[j] ⋅ x)
          3. Applies a pre-entanglement star layer (U_star_pre) using CZ gates connecting qubit 0 with every other qubit.
          4. Applies R_y rotations on each qubit with angles computed as:
                angle_y = rotation_scale * (F^(2)[j] ⋅ x)
          5. Applies a ring entanglement layer (U_ring) using cyclic CZ gates between adjacent qubits.
          6. Applies terminal R_x rotations on each qubit with angles computed as:
                angle_x = rotation_scale * (F^(3)[j] ⋅ x)
          7. Applies a post-entanglement star layer (U_star_post) by re-entangling qubit 0 with all other qubits using CZ gates.
        
        Args:
            x (np.ndarray): 80-dimensional input vector with values in [0.0, 1.0].
        """
        
        # Check that the input has the correct dimensionality
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, but got {x.shape[0]}.")
        
        # Step 1: Apply Hadamard gates to all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply R_z rotations using projection matrix F^(1)
        for qubit in range(self.n_qubits):
            angle_z: float = self.rotation_scale * np.dot(self.F1[qubit, :], x)
            qml.RZ(phi=angle_z, wires=[qubit])
        
        # Step 3: Pre-entanglement star layer (U_star_pre): entangle qubit 0 with all others via CZ gates
        for qubit in range(1, self.n_qubits):
            qml.CZ(wires=[0, qubit])
        
        # Step 4: Apply R_y rotations using projection matrix F^(2)
        for qubit in range(self.n_qubits):
            angle_y: float = self.rotation_scale * np.dot(self.F2[qubit, :], x)
            qml.RY(phi=angle_y, wires=[qubit])
        
        # Step 5: Ring entanglement layer (U_ring): apply cyclic CZ gates between adjacent qubits
        for qubit in range(self.n_qubits):
            neighbor: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
        
        # Step 6: Apply terminal R_x rotations using projection matrix F^(3)
        for qubit in range(self.n_qubits):
            angle_x: float = self.rotation_scale * np.dot(self.F3[qubit, :], x)
            qml.RX(phi=angle_x, wires=[qubit])
        
        # Step 7: Post-entanglement star layer (U_star_post): re-entangle qubit 0 with all others
        for qubit in range(1, self.n_qubits):
            qml.CZ(wires=[0, qubit])
