import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Quad-Split Local Reuploading with Nested Ladder-Diagonal Entanglement Feature Map.

    This feature map divides an 80-dimensional input vector (assumed to be PCA-reduced) into 10 blocks of 8 features, each assigned to one qubit.
    Each 8-feature block is further split into 4 sub-blocks of 2 features each. For qubit i (i=0,...,n_qubits-1), the local rotation angles are computed as:
      θ_(i,1) = Σ (a^(1)_j * x[8*i + j]) for j = 0,1
      θ_(i,2) = Σ (a^(2)_j * x[8*i + j + 2]) for j = 0,1
      θ_(i,3) = Σ (a^(3)_j * x[8*i + j + 4]) for j = 0,1
      θ_(i,4) = Σ (a^(4)_j * x[8*i + j + 6]) for j = 0,1
    A global angle is computed as:
      φ_i = Σ_{j=0}^{79} W_global[i, j] * x[j]

    The rotation sequence applied on each qubit is:
      RY(θ_(i,1)) → RZ(θ_(i,2)) → RY(θ_(i,3)) → RZ(θ_(i,4)) → RY(φ_i)

    After the local rotations, two entanglement layers are applied:
      1. Ladder entanglement: CNOT between qubits i and (i+1) mod n_qubits
      2. Diagonal entanglement: CZ between qubits i and (i+3) mod n_qubits

    This entire structure is repeated for a specified number of layers (reps) to reupload and enrich the input encoding.
    """

    def __init__(self, 
                 n_qubits: int, 
                 reps: int = 1,
                 a_coeffs1: np.ndarray = None, 
                 a_coeffs2: np.ndarray = None, 
                 a_coeffs3: np.ndarray = None, 
                 a_coeffs4: np.ndarray = None, 
                 W_global: np.ndarray = None) -> None:
        """
        Initialize the Quad-Split Local Reuploading feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            reps (int, optional): Number of layers (repetitions) to apply. Defaults to 1.
            a_coeffs1 (np.ndarray, optional): Fixed coefficients for first sub-block (2 elements). Defaults to ones.
            a_coeffs2 (np.ndarray, optional): Fixed coefficients for second sub-block (2 elements). Defaults to ones.
            a_coeffs3 (np.ndarray, optional): Fixed coefficients for third sub-block (2 elements). Defaults to ones.
            a_coeffs4 (np.ndarray, optional): Fixed coefficients for fourth sub-block (2 elements). Defaults to ones.
            W_global (np.ndarray, optional): Fixed global weight matrix of shape (n_qubits, n_qubits*8) for computing global angles. Defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        
        # The input vector is expected to be of dimension n_qubits * 8 (e.g., 10*8 = 80)
        self.input_dim: int = self.n_qubits * 8
        
        # Set default coefficients for each sub-block if not provided
        if a_coeffs1 is None:
            self.a_coeffs1: np.ndarray = np.ones(2)
        else:
            if a_coeffs1.shape[0] != 2:
                raise ValueError("a_coeffs1 must be a 1D array of length 2.")
            self.a_coeffs1 = a_coeffs1

        if a_coeffs2 is None:
            self.a_coeffs2: np.ndarray = np.ones(2)
        else:
            if a_coeffs2.shape[0] != 2:
                raise ValueError("a_coeffs2 must be a 1D array of length 2.")
            self.a_coeffs2 = a_coeffs2

        if a_coeffs3 is None:
            self.a_coeffs3: np.ndarray = np.ones(2)
        else:
            if a_coeffs3.shape[0] != 2:
                raise ValueError("a_coeffs3 must be a 1D array of length 2.")
            self.a_coeffs3 = a_coeffs3

        if a_coeffs4 is None:
            self.a_coeffs4: np.ndarray = np.ones(2)
        else:
            if a_coeffs4.shape[0] != 2:
                raise ValueError("a_coeffs4 must be a 1D array of length 2.")
            self.a_coeffs4 = a_coeffs4

        # Set the global weight matrix; default to a matrix of ones
        if W_global is None:
            self.W_global: np.ndarray = np.ones((self.n_qubits, self.input_dim))
        else:
            if W_global.shape != (self.n_qubits, self.input_dim):
                raise ValueError(f"W_global must have shape ({self.n_qubits}, {self.input_dim}).")
            self.W_global = W_global

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Quad-Split Local Reuploading feature map with nested ladder-diagonal entanglement.

        For each layer (out of reps), the following steps are performed:
          1. For each qubit i:
             a. Partition the 8 features corresponding to qubit i into 4 sub-blocks of 2 features each.
             b. Compute local angles:
                θ_(i,1) = dot(a_coeffs1, x_subblock1)
                θ_(i,2) = dot(a_coeffs2, x_subblock2)
                θ_(i,3) = dot(a_coeffs3, x_subblock3)
                θ_(i,4) = dot(a_coeffs4, x_subblock4)
             c. Compute global angle:
                φ_i = dot(W_global[i], x)
             d. Apply rotations in sequence on qubit i:
                RY(θ_(i,1)) → RZ(θ_(i,2)) → RY(θ_(i,3)) → RZ(θ_(i,4)) → RY(φ_i)
          2. Apply ladder entanglement:
             For each qubit i, apply CNOT between qubit i and qubit (i+1) mod n_qubits.
          3. Apply diagonal entanglement:
             For each qubit i, apply CZ between qubit i and qubit (i+3) mod n_qubits.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits*8,). Expected to be 80-dimensional for n_qubits=10.
        """
        # Check input dimension
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")
        
        # Repeat the full encoding and entanglement structure for the specified number of layers
        for layer in range(self.reps):
            # Apply local rotations on each qubit
            for i in range(self.n_qubits):
                block_start: int = i * 8
                
                # Partition the block into four sub-blocks of 2 features each
                subblock1: np.ndarray = x[block_start : block_start + 2]    # features 0-1
                subblock2: np.ndarray = x[block_start + 2 : block_start + 4]  # features 2-3
                subblock3: np.ndarray = x[block_start + 4 : block_start + 6]  # features 4-5
                subblock4: np.ndarray = x[block_start + 6 : block_start + 8]  # features 6-7
                
                # Compute local rotation angles for the four sub-blocks
                theta_1: float = float(np.dot(self.a_coeffs1, subblock1))
                theta_2: float = float(np.dot(self.a_coeffs2, subblock2))
                theta_3: float = float(np.dot(self.a_coeffs3, subblock3))
                theta_4: float = float(np.dot(self.a_coeffs4, subblock4))
                
                # Compute the global angle for qubit i
                phi_global: float = float(np.dot(self.W_global[i], x))
                
                # Apply the rotation sequence on qubit i
                qml.RY(phi=theta_1, wires=[i])
                qml.RZ(phi=theta_2, wires=[i])
                qml.RY(phi=theta_3, wires=[i])
                qml.RZ(phi=theta_4, wires=[i])
                qml.RY(phi=phi_global, wires=[i])
            
            # Ladder entanglement: CNOT between each qubit and its neighbor (modulo n_qubits)
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # Diagonal entanglement: CZ between each qubit and the qubit offset by 3 (modulo n_qubits)
            for i in range(self.n_qubits):
                target = (i + 3) % self.n_qubits
                qml.CZ(wires=[i, target])
