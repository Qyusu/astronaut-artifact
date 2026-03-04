import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed


class HybridProjectionMixedEntanglementFeatureMap(BaseFeatureMap):
    """
    Hybrid Projection and Mixed Entanglement Feature Map.

    This feature map first partitions the 80-dimensional normalized PCA-reduced MNIST input into 10 groups of 8 features
    (one per qubit). Instead of mapping each feature directly, a fixed, precomputed linear projection matrix A (of size 4×8)
    is used to compute four rotation angles per qubit as follows:

      angle_k = π * (A_{k,1} * x₁ + A_{k,2} * x₂ + ... + A_{k,8} * x₈)  for k = 1,2,3,4.

    Each qubit then undergoes the rotations RZ, RX, RY, and RZ with the computed angles.

    The entanglement strategy alternates between:
      - A local, ring-based controlled-Z (CZ) layer (nearest-neighbor interactions in a ring), and
      - A global, all-to-all controlled-phase (CP) layer where a ControlledPhaseShift gate is applied between every pair of qubits.

    The projection matrices are fixed and non-trainable. A different projection matrix A^(l) is
    used for each layer l (repetition). If no projection matrix is provided, a default matrix is used
    (with varied weights across rows to differentiate the rotations).
    """

    def __init__(
        self,
        n_qubits: int = 10,
        reps: int = 2,
        projection_matrices: 'Optional[Union[np.ndarray, list]]' = None
    ) -> None:
        """
        Initialize the Hybrid Projection and Mixed Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 2.
            projection_matrices (np.ndarray or list, optional): Either a single 4×8 projection matrix or a list of such matrices
                (one per layer). If None, a default projection matrix is used for all layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

        # Process the projection matrices
        # Each projection matrix should be of shape (4, 8).
        if projection_matrices is None:
            # Define a default projection matrix with varied weights
            default_matrix = np.array([
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 2, 3, 4, 5, 6, 7, 8],
                [8, 7, 6, 5, 4, 3, 2, 1],
                [1, -1, 1, -1, 1, -1, 1, -1]
            ], dtype=float) / 8.0
            self.projection_matrices = [default_matrix.copy() for _ in range(reps)]
        elif isinstance(projection_matrices, np.ndarray):
            # If a single matrix is provided, replicate it across layers
            if projection_matrices.shape != (4, 8):
                raise ValueError(f"Projection matrix must be of shape (4,8), got {projection_matrices.shape}.")
            self.projection_matrices = [projection_matrices.copy() for _ in range(reps)]
        elif isinstance(projection_matrices, list):
            if len(projection_matrices) != reps:
                raise ValueError(f"Number of projection matrices ({len(projection_matrices)}) must match the number of layers (reps={reps}).")
            for idx, mat in enumerate(projection_matrices):
                if not isinstance(mat, np.ndarray) or mat.shape != (4, 8):
                    raise ValueError(f"Each projection matrix must be a numpy array of shape (4,8). Error at index {idx}.")
            self.projection_matrices = projection_matrices
        else:
            raise ValueError("projection_matrices must be either None, a numpy array of shape (4,8), or a list of such arrays.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Projection and Mixed Entanglement Feature Map.

        The 80-dimensional input is divided into 10 groups of 8 features. For each layer l and each qubit j, the linear
        projection matrix for that layer (of shape 4×8) is used to compute four rotation angles by taking the dot product with
        the assigned feature group. The qubit undergoes rotations RZ, RX, RY, RZ in that order with the computed angles.

        After the rotations, an entanglement layer is applied. This layer alternates between:
         - Local ring-based CZ entanglement (if layer index l is even): Each qubit is entangled with its neighbor in a ring.
         - Global all-to-all CP entanglement (if layer index l is odd): Every pair of qubits is entangled via ControlledPhaseShift
           with a fixed phase of π/2.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}")

        # Loop over each encoding layer
        for l in range(self.reps):
            # Use the projection matrix for this layer
            A = self.projection_matrices[l]  # Shape (4,8)
            
            # Apply rotations for each qubit
            for j in range(self.n_qubits):
                # Extract the group of 8 features for qubit j
                group_features = x[8 * j : 8 * (j + 1)]
                
                # Compute the 4 rotation angles: dot product of each row of A with the group features, scaled by π
                angles = np.pi * np.dot(A, group_features)  # angles is a 1D array of length 4
                
                # Apply the sequence of rotations: RZ, RX, RY, RZ
                qml.RZ(phi=angles[0], wires=j)
                qml.RX(phi=angles[1], wires=j)
                qml.RY(phi=angles[2], wires=j)
                qml.RZ(phi=angles[3], wires=j)
            
            # Apply the entanglement layer
            if l % 2 == 0:
                # Local ring-based entanglement: entangle each qubit with its neighbor in a ring
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
            else:
                # Global all-to-all controlled-phase entanglement: apply CP gate between every pair of qubits
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.ControlledPhaseShift(phi=np.pi/2, wires=[i, j])
