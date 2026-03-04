import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisEmbeddingWithDistributedGlobalEntanglementAndTerminalPhaseCorrectionFeatureMap(BaseFeatureMap):
    """Dual-Axis Embedding with Distributed Global Entanglement and Terminal Phase Correction Feature Map.

    This feature map implements the following steps:
      1. Apply Hadamard gates to all qubits to initialize a uniform superposition.
      2. Compute rotation angles for R_z gates using a fixed 10x80 projection matrix F^(1) and apply R_z rotations.
      3. Apply a global entanglement layer via a cyclic ring of Controlled-Z (CZ) gates.
      4. Compute rotation angles for R_y gates using a second fixed 10x80 projection matrix F^(2) and apply R_y rotations.
      5. Apply a second global entanglement layer (cyclic ring of CZ gates).
      6. Compute rotation angles for R_x gates using a third fixed 10x80 projection matrix F^(3) and apply R_x rotations as a terminal phase correction.
      7. Apply a final global entanglement layer (cyclic ring of CZ gates) to consolidate the encoded information.
      
    The overall circuit is given by:

      Φ(x) = U_global^(final) [ ⊗_{j=1}^{n_qubits} R_x(2π · (F^(3)_j · x)) · U_global^(2) · ( ⊗_{j=1}^{n_qubits} R_y(2π · (F^(2)_j · x)) · U_global^(1) · ( ⊗_{j=1}^{n_qubits} R_z(2π · (F^(1)_j · x)) · H^{⊗n_qubits} ) ) ]
      
    where U_global^(1), U_global^(2) and U_global^(final) are implemented as cyclic rings of CZ gates.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """Initialize the Dual-Axis Embedding feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this design).
            rotation_scale (float, optional): Scaling factor for rotation angles (default is 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80  # Input data is 80-dimensional
        
        # Initialize fixed projection matrices for embedding.
        # Each projection matrix is of shape (n_qubits, input_dim) and is derived from an orthogonal basis.
        # Here, we generate three different fixed matrices using distinct random seeds.
        self.F1: np.ndarray = np.linalg.qr(np.random.RandomState(42).randn(self.input_dim, self.input_dim))[0][:self.n_qubits, :]
        self.F2: np.ndarray = np.linalg.qr(np.random.RandomState(43).randn(self.input_dim, self.input_dim))[0][:self.n_qubits, :]
        self.F3: np.ndarray = np.linalg.qr(np.random.RandomState(44).randn(self.input_dim, self.input_dim))[0][:self.n_qubits, :]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the dual-axis embedding feature map with distributed global entanglement and terminal phase correction.
        
        The circuit performs the following operations:
          1. Apply Hadamard gates on all qubits to create uniform superposition.
          2. For each qubit j, compute angle_z = 2π * (F1[j] · x) and apply an R_z rotation.
          3. Apply a global entanglement layer via a cyclic ring of CZ gates.
          4. For each qubit j, compute angle_y = 2π * (F2[j] · x) and apply an R_y rotation.
          5. Apply a second global entanglement layer (cyclic ring of CZ gates).
          6. For each qubit j, compute angle_x = 2π * (F3[j] · x) and apply an R_x rotation as a terminal phase correction.
          7. Apply a final global entanglement layer (cyclic ring of CZ gates).
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        
        # Validate input dimensions
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, but got {x.shape[0]}.")
        
        # Step 1: Apply Hadamard gates on all qubits to generate uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply R_z rotations using the first projection matrix F1
        for qubit in range(self.n_qubits):
            angle_z: float = self.rotation_scale * np.dot(self.F1[qubit, :], x)
            qml.RZ(phi=angle_z, wires=[qubit])
        
        # Step 3: Global entanglement layer (cyclic ring of CZ gates after R_z rotations)
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Step 4: Apply R_y rotations using the second projection matrix F2
        for qubit in range(self.n_qubits):
            angle_y: float = self.rotation_scale * np.dot(self.F2[qubit, :], x)
            qml.RY(phi=angle_y, wires=[qubit])
        
        # Step 5: Second global entanglement layer (cyclic ring of CZ gates after R_y rotations)
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Step 6: Apply terminal phase correction with R_x rotations using the third projection matrix F3
        for qubit in range(self.n_qubits):
            angle_x: float = self.rotation_scale * np.dot(self.F3[qubit, :], x)
            qml.RX(phi=angle_x, wires=[qubit])
        
        # Step 7: Final global entanglement layer (cyclic ring of CZ gates after R_x rotations)
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
