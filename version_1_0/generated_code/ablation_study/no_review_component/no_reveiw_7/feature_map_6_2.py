import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDualAxisEmbeddingWithReducedEntanglementComplexityFeatureMap(BaseFeatureMap):
    """
    Optimized Dual-Axis Embedding with Reduced Entanglement Complexity feature map.

    This feature map implements the following steps on a 10-qubit system:
      1. Applies Hadamard gates to all qubits, creating an equal superposition of states.
      2. Computes rotation angles for R_z gates by projecting the 80-dimensional input using a fixed 10x80 projection matrix (F^(1)).
         The angles are scaled by a factor (default 2π) to map the data onto the qubits' phase space.
      3. Applies a minimal entanglement layer using a ring of CNOT gates, establishing correlations between adjacent qubits.
      4. Computes rotation angles for R_y gates via a second fixed 10x80 projection matrix (F^(2)), providing a complementary encoding axis.
      5. Applies a final global entanglement layer in a cyclic ring of CZ gates, linking each qubit with its neighbor to consolidate the state.

    The overall operation is given by:
      Φ(x) = U_global [ ⨂_j R_y(2π Σ_i F^(2)_(ji)x_i) · U_entangle · ⨂_j R_z(2π Σ_i F^(1)_(ji)x_i) · H^{⊗10} ] |0⟩^{⊗10}
    where U_entangle is implemented as a ring of CNOT gates and U_global as a ring of CZ gates.

    Note: Although the design is general, it is configured for a 10-qubit simulator and an 80-dimensional (PCA-reduced) input.
    """
    def __init__(self, 
                 n_qubits: int, 
                 rotation_scale: float = 2 * np.pi, 
                 projection1: np.ndarray = None, 
                 projection2: np.ndarray = None) -> None:
        """
        Initialize the Optimized Dual-Axis Embedding with Reduced Entanglement Complexity feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 in this configuration).
            rotation_scale (float, optional): Scaling factor for rotation angles (default is 2π).
            projection1 (np.ndarray, optional): Fixed projection matrix (shape: [n_qubits, 80]) for R_z rotations. 
                                                If None, a default matrix will be generated.
            projection2 (np.ndarray, optional): Fixed projection matrix (shape: [n_qubits, 80]) for R_y rotations. 
                                                If None, a default matrix will be generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.input_dim: int = 80

        # Create default fixed projection matrices if not provided
        # The matrices are of shape (n_qubits, input_dim) and are non-trainable.
        # Here, we use simple linear scaling factors that vary across qubits to differentiate the embeddings.
        if projection1 is None:
            # For F^(1), we use a matrix whose rows linearly increase from 0.5 to 1.0
            self.projection1: np.ndarray = (np.outer(np.linspace(0.5, 1.0, self.n_qubits), np.ones(self.input_dim))) / self.input_dim
        else:
            self.projection1 = projection1

        if projection2 is None:
            # For F^(2), we use a matrix whose rows linearly decrease from 1.0 to 0.5
            self.projection2: np.ndarray = (np.outer(np.linspace(1.0, 0.5, self.n_qubits), np.ones(self.input_dim))) / self.input_dim
        else:
            self.projection2 = projection2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The circuit is built by executing the following steps:
          1. Apply Hadamard gates to all qubits to prepare an equal superposition.
          2. Compute and apply R_z rotations on each qubit using angles derived from the fixed projection F^(1).
          3. Apply a minimal entanglement layer using a ring of CNOT gates across all qubits.
          4. Compute and apply R_y rotations on each qubit using angles derived from the second fixed projection F^(2).
          5. Apply a global entanglement layer using a cyclic ring of CZ gates connecting each qubit to its neighbor.

        Args:
            x (np.ndarray): Input feature vector with 80 features (shape: (80,)).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector must have {self.input_dim} features (shape: (80,)), but got {x.shape[0]}.")

        # Step 1: Apply Hadamard gates on all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 2: Compute and apply R_z rotations using the first fixed projection matrix (F^(1))
        for j in range(self.n_qubits):
            angle_rz = self.rotation_scale * np.dot(self.projection1[j], x)
            qml.RZ(phi=angle_rz, wires=[j])

        # Step 3: Apply a minimal entanglement layer using a ring of CNOT gates
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])

        # Step 4: Compute and apply R_y rotations using the second fixed projection matrix (F^(2))
        for j in range(self.n_qubits):
            angle_ry = self.rotation_scale * np.dot(self.projection2[j], x)
            qml.RY(phi=angle_ry, wires=[j])

        # Step 5: Apply a global entanglement layer with ring connectivity using CZ gates
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
