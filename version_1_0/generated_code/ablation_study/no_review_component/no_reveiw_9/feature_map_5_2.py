import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Structured Block Reuploading with Layered Ladder and Skip Entanglement Feature Map.

    This feature map divides the 80-dimensional input into 10 sequential blocks of 8 features each, and then further splits each block into two groups of 4 features.
    For each qubit i (i = 0, 1, ..., n_qubits-1), the following angles are computed:
        - First local angle:  φ_i^(1) = ∑_{j=1}^{4} a_j * x[8*i + j - 1]
        - Second local angle: φ_i^(2) = ∑_{j=5}^{8} b_j * x[8*i + j - 1]
        - Global angle:       φ_i^(global) = ∑_{j=1}^{80} W_global[i, j-1] * x[j-1]
    The rotation sequence on each qubit is:
        RY(φ_i^(1)) → RZ(φ_i^(global)) → RY(φ_i^(2))
    After applying these rotations to all qubits, two entanglement layers are applied:
        1. Ladder entanglement: Connect each qubit to its immediate neighbor (i and i+1 for i = 0,...,n_qubits-2).
        2. Skip entanglement:   Connect each qubit with the qubit two positions ahead (i and (i+2) mod n_qubits).
    The entire procedure is repeated over L layers (specified by the 'reps' parameter) to enhance the kernel's expressivity.

    Note:
      The parameters a (a_coeffs), b (b_coeffs), and W_global are fixed and non-trainable.
    """

    def __init__(self, n_qubits: int, reps: int = 1,
                 a_coeffs: np.ndarray = None,
                 b_coeffs: np.ndarray = None,
                 W_global: np.ndarray = None) -> None:
        """
        Initialize the Structured Block Reuploading feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10 (8 features per qubit).
            reps (int, optional): Number of layers (repetitions) to apply. Defaults to 1.
            a_coeffs (np.ndarray, optional): Fixed coefficients for the first 4 features of each block. Should be a 1D array of length 4. Defaults to ones.
            b_coeffs (np.ndarray, optional): Fixed coefficients for the last 4 features of each block. Should be a 1D array of length 4. Defaults to ones.
            W_global (np.ndarray, optional): Fixed global weight matrix of shape (n_qubits, n_qubits*8) for computing global angles. Defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

        # Expected input dimension is n_qubits * 8 (e.g., 10 * 8 = 80)
        self.input_dim: int = self.n_qubits * 8

        # Set default coefficients for the first local angle if not provided
        if a_coeffs is None:
            self.a_coeffs: np.ndarray = np.ones(4)
        else:
            if a_coeffs.shape[0] != 4:
                raise ValueError("a_coeffs must be a 1D array of length 4.")
            self.a_coeffs = a_coeffs

        # Set default coefficients for the second local angle if not provided
        if b_coeffs is None:
            self.b_coeffs: np.ndarray = np.ones(4)
        else:
            if b_coeffs.shape[0] != 4:
                raise ValueError("b_coeffs must be a 1D array of length 4.")
            self.b_coeffs = b_coeffs

        # Set the global weight matrix; default to a matrix of ones
        if W_global is None:
            self.W_global: np.ndarray = np.ones((self.n_qubits, self.input_dim))
        else:
            if W_global.shape != (self.n_qubits, self.input_dim):
                raise ValueError(f"W_global must have shape ({self.n_qubits}, {self.input_dim}).")
            self.W_global = W_global

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Structured Block Reuploading feature map.

        Steps:
          1. Partition the 80-dimensional input vector into 10 blocks of 8 features each.
          2. For each qubit i:
                a. Compute the first local rotation angle φ_i^(1) using the first 4 features of the block.
                b. Compute the second local rotation angle φ_i^(2) using the last 4 features of the block.
                c. Compute the global rotation angle φ_i^(global) using the entire input vector x.
                d. Apply the rotation sequence: RY(φ_i^(1)) → RZ(φ_i^(global)) → RY(φ_i^(2)).
          3. Apply ladder entanglement: Connect each qubit i to qubit i+1 for i = 0 to n_qubits-2.
          4. Apply skip entanglement: Connect each qubit i to qubit (i+2) mod n_qubits for i = 0 to n_qubits-1.
          5. Repeat the above steps for the number of layers specified by reps.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits*8,). Expected to be 80-dimensional for n_qubits=10.
        """
        # Verify the input dimension
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")

        # Repeat the encoding and entanglement structure over the specified number of layers
        for layer in range(self.reps):
            # Apply rotations on each qubit
            for i in range(self.n_qubits):
                block_start: int = i * 8
                
                # Extract the first 4 features for φ^(1)
                x_block_first: np.ndarray = x[block_start:block_start+4]
                # Extract the last 4 features for φ^(2)
                x_block_second: np.ndarray = x[block_start+4:block_start+8]

                # Compute first local angle φ_i^(1)
                phi_local1: float = float(np.dot(self.a_coeffs, x_block_first))
                
                # Compute second local angle φ_i^(2)
                phi_local2: float = float(np.dot(self.b_coeffs, x_block_second))
                
                # Compute global angle φ_i^(global)
                phi_global: float = float(np.dot(self.W_global[i], x))
                
                # Apply the rotation sequence on qubit i
                qml.RY(phi=phi_local1, wires=[i])
                qml.RZ(phi=phi_global, wires=[i])
                qml.RY(phi=phi_local2, wires=[i])
            
            # Ladder entanglement: Connect each qubit with its immediate neighbor (open chain)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i+1])
            
            # Skip entanglement: Connect each qubit with the qubit two positions ahead (using modulo for wrapping)
            for i in range(self.n_qubits):
                target: int = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, target])
