import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisEmbeddingWithAsymmetricGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Dual-Axis Embedding with Asymmetric Global Entanglement feature map.

    This feature map applies the following sequence on a 10-qubit system:
      1. Apply Hadamard gates on each qubit to prepare a uniform superposition state.
      2. Apply R_z rotations on each qubit with angles computed via a fixed 10×80 projection matrix F^(1).
         The angles are given by: rotation_scale * (F^(1)_j ⋅ x), ensuring the values fall within the optimal [0, 2π] range.
      3. Execute a ring-based entanglement layer (U_ring) by applying cyclic Controlled‑Z (CZ) gates connecting each qubit to its neighbor.
      4. Apply R_y rotations on each qubit with angles computed via a second fixed projection matrix F^(2).
      5. Apply terminal R_x rotations on each qubit with angles computed via a third fixed projection matrix F^(3).
      6. Conclude with a star-type global entanglement layer (U_star) that entangles a designated central qubit (qubit 0) with all others via CZ gates.

    The fixed projection matrices are pre-calibrated and normalized based on the input data distribution, ensuring that the rotation angles
    remain within the desired dynamic range when scaled by 2π.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int): Number of qubits (should be 10 for this design).
            rotation_scale (float, optional): Scaling factor for the rotation angles (default is 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80  # The input vector x has 80 dimensions

        # Initialize fixed projection matrices F^(1), F^(2), F^(3).
        # Each matrix has shape (n_qubits, input_dim) and is pre-calibrated and normalized so that each row sums to 1.
        rng1 = np.random.RandomState(100)
        rng2 = np.random.RandomState(101)
        rng3 = np.random.RandomState(102)
        F1_raw = rng1.rand(self.n_qubits, self.input_dim)
        F2_raw = rng2.rand(self.n_qubits, self.input_dim)
        F3_raw = rng3.rand(self.n_qubits, self.input_dim)
        
        # Normalize each row to ensure the resulting dot product with x remains within the desired scale.
        self.F1: np.ndarray = np.array([row / np.sum(row) for row in F1_raw])
        self.F2: np.ndarray = np.array([row / np.sum(row) for row in F2_raw])
        self.F3: np.ndarray = np.array([row / np.sum(row) for row in F3_raw])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Axis Embedding with Asymmetric Global Entanglement feature map.
        
        The circuit performs the following steps:
          1. Applies Hadamard gates to all qubits, preparing a uniform superposition.
          2. Applies R_z rotations on all qubits with angles determined by F^(1) and the input x:
             angle_z = rotation_scale * (F^(1)_j ⋅ x).
          3. Applies a ring entanglement layer by performing cyclic CZ gates connecting each qubit with its neighbor.
          4. Applies R_y rotations using F^(2) with angles:
             angle_y = rotation_scale * (F^(2)_j ⋅ x).
          5. Applies terminal R_x rotations using F^(3) with angles:
             angle_x = rotation_scale * (F^(3)_j ⋅ x).
          6. Concludes with a star-type global entanglement layer that entangles the central qubit (qubit 0) with all others via CZ gates.
        
        Args:
            x (np.ndarray): 80-dimensional input vector with values in the range [0.0, 1.0].
        """
        
        # Validate input dimensions
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, but got {x.shape[0]}.")
        
        # Step 1: Apply Hadamard gates to all qubits to create a uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply R_z rotations using the first projection matrix F^(1)
        for qubit in range(self.n_qubits):
            angle_z: float = self.rotation_scale * np.dot(self.F1[qubit, :], x)
            qml.RZ(phi=angle_z, wires=[qubit])
        
        # Step 3: Apply ring-based entanglement (U_ring) using cyclic CZ gates
        for qubit in range(self.n_qubits):
            neighbor: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
        
        # Step 4: Apply R_y rotations using the second projection matrix F^(2)
        for qubit in range(self.n_qubits):
            angle_y: float = self.rotation_scale * np.dot(self.F2[qubit, :], x)
            qml.RY(phi=angle_y, wires=[qubit])
        
        # Step 5: Apply terminal R_x rotations using the third projection matrix F^(3)
        for qubit in range(self.n_qubits):
            angle_x: float = self.rotation_scale * np.dot(self.F3[qubit, :], x)
            qml.RX(phi=angle_x, wires=[qubit])
        
        # Step 6: Apply star-type global entanglement (U_star) by entangling the central qubit (qubit 0) with all others
        for qubit in range(1, self.n_qubits):
            qml.CZ(wires=[0, qubit])
