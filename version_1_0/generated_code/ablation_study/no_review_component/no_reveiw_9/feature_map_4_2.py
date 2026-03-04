import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Integrated Hierarchical and Global Reuploading with Scaled Composite Entanglement Feature Map.

    This feature map performs the following steps:
      1. L2-normalizes the 80-dimensional input vector to control the range of rotation angles.
      2. Partitions the normalized vector into 10 subsets (blocks) of 8 features each, assigning one block to each qubit.
      3. Computes two rotation angles for each qubit:
           - Local angle (phi_local): a fixed linear combination of the block features using predetermined coefficients a.
           - Global angle (phi_global): calculated from the entire normalized input via a fixed weight matrix W_global, scaled by lambda_val.
      4. Applies a three-step rotation on each qubit: RY(local) -> RZ(global) -> RY(local).
      5. Implements composite entanglement in two layers:
           - Ladder entanglement: connects adjacent qubits using CNOT gates.
           - Star entanglement: connects a designated central qubit to all other qubits using CNOT gates.

    The entire process can be repeated for a specified number of layers (reps).

    Formula (per layer l):
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_star · U_ladder · ⨂₍ᵢ₌₁₎¹⁰ ( R_y(φ_i^(local)) · R_z(φ_i^(global)) · R_y(φ_i^(local)) ) ] |0⟩^(⊗10),
    where
      φ_i^(local)  = Σ₍ⱼ₌₁₎⁸ a_j * x_{8(i-1)+j}     and
      φ_i^(global) = lambda_val * Σ₍ⱼ₌₁₎⁸⁰ W_global[i,j] * x_j.

    Note: All parameters (a, W_global, lambda_val) are fixed and non-trainable.
    """

    def __init__(self, n_qubits: int, reps: int = 1, lambda_val: float = 1.0, 
                 a_coeffs: np.ndarray = None, W_global: np.ndarray = None) -> None:
        """
        Initialize the Integrated Hierarchical and Global Reuploading with Scaled Composite Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10 (with 8 features per qubit).
            reps (int, optional): Number of repetitions (layers) of the encoding and entanglement operations. Defaults to 1.
            lambda_val (float, optional): Scaling constant for the global rotation angles. Defaults to 1.0.
            a_coeffs (np.ndarray, optional): Fixed coefficients for local encoding; should be a 1D array of 8 elements.
                                              Defaults to an array of ones if not provided.
            W_global (np.ndarray, optional): Fixed global weight matrix with shape (n_qubits, n_qubits*8) for computing global angles.
                                             Defaults to a matrix of ones if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_val: float = lambda_val
        
        # Expected input dimension
        self.input_dim: int = self.n_qubits * 8
        
        # Set the predetermined local coefficients (a) for 8 features per qubit
        if a_coeffs is None:
            self.a_coeffs: np.ndarray = np.ones(8)  # default: all ones
        else:
            if a_coeffs.shape[0] != 8:
                raise ValueError("a_coeffs must be a 1D array of length 8.")
            self.a_coeffs = a_coeffs
        
        # Set the fixed global weight matrix W_global
        if W_global is None:
            self.W_global: np.ndarray = np.ones((self.n_qubits, self.input_dim))
        else:
            if W_global.shape != (self.n_qubits, self.input_dim):
                raise ValueError(f"W_global must have shape ({self.n_qubits}, {self.input_dim}).")
            self.W_global = W_global

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        Steps:
          1. L2-normalize the input vector x.
          2. Partition the normalized vector into blocks of 8 features per qubit.
          3. For each qubit, compute the local angle (dot product with a_coeffs) and the global angle (lambda_val * dot(W_global row, x)).
          4. Apply a three-step rotation: RY(local) -> RZ(global) -> RY(local).
          5. Apply composite entanglement:
               - Ladder entanglement: CNOT between adjacent qubits.
               - Star entanglement: CNOTs from a designated central qubit to all other qubits.
          6. Repeat the above for the number of repetitions (reps).

        Args:
            x (np.ndarray): Input data array of shape (n_qubits*8,). Expected to be 80-dimensional for n_qubits=10.
        """
        # Verify input dimensions
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must be of dimension {self.input_dim}, got {x.shape[0]} instead.")
        
        # L2-normalize the input vector to control rotation scales
        norm: float = np.linalg.norm(x)
        if norm == 0:
            raise ValueError("The input vector has zero norm; cannot perform L2 normalization.")
        x_normalized: np.ndarray = x / norm
        
        # Repeat encoding and entanglement layers as specified by reps
        for layer in range(self.reps):
            # Local rotations for each qubit
            for i in range(self.n_qubits):
                # Partition the normalized input into a block of 8 features for qubit i
                start_idx: int = i * 8
                end_idx: int = (i + 1) * 8
                x_block: np.ndarray = x_normalized[start_idx:end_idx]
                
                # Compute local rotation angle for qubit i using fixed coefficients
                phi_local: float = float(np.dot(self.a_coeffs, x_block))
                
                # Compute global rotation angle for qubit i using the global weight matrix
                phi_global: float = float(self.lambda_val * np.dot(self.W_global[i], x_normalized))
                
                # Apply the three-step rotation on qubit i
                qml.RY(phi=phi_local, wires=[i])
                qml.RZ(phi=phi_global, wires=[i])
                qml.RY(phi=phi_local, wires=[i])
            
            # Composite Entanglement
            # Ladder entanglement: connect adjacent qubits via CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Star entanglement: connect a central qubit to all other qubits
            central_qubit: int = self.n_qubits // 2
            for i in range(self.n_qubits):
                if i != central_qubit:
                    qml.CNOT(wires=[central_qubit, i])
