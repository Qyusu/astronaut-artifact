import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisEmbeddingWithIntermediateGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Axis Embedding with Intermediate Global Entanglement Feature Map.

    This feature map implements a dual-axis encoding strategy on a quantum circuit. The operations are as follows:
      1. Apply Hadamard gates to all qubits to prepare an equal superposition.
      2. Compute rotation angles for R_z gates using a fixed orthogonal projection matrix F1 (of shape (n_qubits, 80)) applied to the normalized input,
         scaled by 2π, thereby encoding phase information along the Z axis.
      3. Apply an intermediate global entanglement layer as a cyclic ring of CZ gates connecting each qubit to its immediate neighbor.
      4. Compute rotation angles for R_y gates using a second fixed orthogonal projection matrix F2 (of shape (n_qubits, 80)) applied to the input,
         scaled by 2π, thereby encoding complementary phase information along the Y axis.
      5. Apply a final global entanglement layer, again as a cyclic ring of CZ gates, to mix the encoded information.

    The resulting circuit is given by:

      Φ(x) = U_global^(2) [ (⊗_j R_y(2π * (F2[j] · x))) · U_global^(1) [ (⊗_j R_z(2π * (F1[j] · x))) · H^(⊗ n_qubits) ] ] |0⟩^(⊗ n_qubits)

    where U_global^(1) and U_global^(2) are cyclic rings of CZ gates connecting qubit j to qubit (j+1) mod n_qubits.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 2 * np.pi) -> None:
        """Initialize the Dual-Axis Embedding with Intermediate Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this configuration).
            rotation_scale (float, optional): Scaling factor for rotation angles (default is 2π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80  # Expecting an 80-dimensional input

        # Generate fixed projection matrices for R_z and R_y rotations.
        # Each matrix is orthogonal and of shape (n_qubits, input_dim).
        rng1 = np.random.default_rng(0)
        Q1, _ = np.linalg.qr(rng1.standard_normal((self.input_dim, self.input_dim)))
        self.F1: np.ndarray = Q1[:self.n_qubits, :]

        rng2 = np.random.default_rng(1)
        Q2, _ = np.linalg.qr(rng2.standard_normal((self.input_dim, self.input_dim)))
        self.F2: np.ndarray = Q2[:self.n_qubits, :]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the dual-axis embedding with intermediate global entanglement feature map.

        The circuit performs the following steps:
          1. Applies Hadamard gates to all qubits to prepare an equal superposition.
          2. Computes R_z rotation angles using the projection matrix F1 and applies R_z gates.
          3. Applies an intermediate global entanglement layer implemented as a cyclic ring of CZ gates.
          4. Computes R_y rotation angles using the projection matrix F2 and applies R_y gates.
          5. Applies a final global entanglement layer implemented as a cyclic ring of CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Verify the input dimension
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features, but got {x.shape[0]}.")

        # 1. Apply Hadamard gates to all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # 2. Compute and apply R_z rotations using the projection matrix F1
        for qubit in range(self.n_qubits):
            angle_z = self.rotation_scale * np.dot(self.F1[qubit, :], x)
            qml.RZ(phi=angle_z, wires=[qubit])

        # 3. Apply intermediate global entanglement layer: cyclic ring of CZ gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 4. Compute and apply R_y rotations using the projection matrix F2
        for qubit in range(self.n_qubits):
            angle_y = self.rotation_scale * np.dot(self.F2[qubit, :], x)
            qml.RY(phi=angle_y, wires=[qubit])

        # 5. Apply final global entanglement layer: cyclic ring of CZ gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
