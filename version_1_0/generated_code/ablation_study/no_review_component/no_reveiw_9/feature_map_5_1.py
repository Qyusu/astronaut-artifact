import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Block Reuploading with Interleaved Local-Global Encoding and Diagonal Entanglement Feature Map.

    This feature map performs the following operations:
      1. The 80-dimensional input (PCA-reduced) is partitioned into 10 sequential blocks of 8 features each, with each block assigned to one qubit.
      2. For each qubit i:
            - A local rotation angle is computed as:
                 φ_i^(local) = ∑_{j=1}^{8} a_j * x_{8(i-1)+j},
              where a_j are fixed scaling coefficients.
            - A global rotation angle is computed as:
                 φ_i^(global) = ∑_{j=1}^{80} W_{ij} * x_j,
              where W is a fixed 10×80 weight matrix.
      3. Each qubit undergoes a three-step rotation sequence: RY(local) → RZ(global) → RY(local).
      4. To integrate information across qubits, two entanglement layers are applied:
            - Ring entanglement: CNOT gates connect qubit i to qubit (i+1) mod 10.
            - Diagonal entanglement: CNOT gates connect qubit i to qubit (i+3) mod 10.
      5. The entire structure is repeated L times (reps) to enhance the kernel's expressivity.

    Formula per layer l:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_diag · U_ring · ⨂₍ᵢ₌₁₎¹⁰ ( R_y(φ_i^(local)) R_z(φ_i^(global)) R_y(φ_i^(local)) ) ] |0⟩^(⊗10),
    where
      φ_i^(local)  = ∑₍ⱼ₌₁₎⁸ a_j * x_{8(i-1)+j},
      φ_i^(global) = ∑₍ⱼ₌₁₎⁸⁰ W_{ij} * x_j.

    Note: The parameters a (a_coeffs) and W (W_global) are fixed and non-trainable.
    """

    def __init__(self, n_qubits: int, reps: int = 1, 
                 a_coeffs: np.ndarray = None, 
                 W_global: np.ndarray = None) -> None:
        """
        Initialize the Optimized Block Reuploading feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10 (with 8 features per qubit).
            reps (int, optional): Number of repetitions (layers) to apply. Defaults to 1.
            a_coeffs (np.ndarray, optional): Fixed 1D array of 8 coefficients for local encoding. Defaults to an array of ones.
            W_global (np.ndarray, optional): Fixed global weight matrix of shape (n_qubits, n_qubits*8) for computing global angles.
                                              Defaults to a matrix of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        
        # Expected input dimension is n_qubits * 8 (e.g., 10*8 = 80)
        self.input_dim: int = self.n_qubits * 8
        
        # Set fixed local coefficients; default is an array of ones if not provided
        if a_coeffs is None:
            self.a_coeffs: np.ndarray = np.ones(8)
        else:
            if a_coeffs.shape[0] != 8:
                raise ValueError("a_coeffs must be a 1D array of length 8.")
            self.a_coeffs = a_coeffs
        
        # Set the fixed global weight matrix; default is a matrix of ones if not provided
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
          1. Partition the 80-dimensional input vector into 10 blocks of 8 features each.
          2. For each qubit i:
                a. Compute the local rotation angle: φ_i^(local) = dot(a_coeffs, block of 8 features).
                b. Compute the global rotation angle: φ_i^(global) = dot(W_global[i], x).
                c. Apply a three-step rotation: RY(local) → RZ(global) → RY(local).
          3. Apply ring entanglement by connecting each qubit i with qubit (i+1) mod n_qubits using CNOT.
          4. Apply diagonal entanglement by connecting each qubit i with qubit (i+3) mod n_qubits using CNOT.
          5. Repeat the above layers for the specified number of repetitions (reps).

        Args:
            x (np.ndarray): Input data array of shape (n_qubits*8,). Expected to be 80-dimensional for n_qubits=10.
        """
        # Verify the input dimension
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must be of dimension {self.input_dim}, got {x.shape[0]} instead.")
        
        # Repeat the encoding and entanglement layers as many times as specified by reps
        for layer in range(self.reps):
            # Local and global rotations for each qubit
            for i in range(self.n_qubits):
                # Extract block of 8 features for qubit i
                start_idx: int = i * 8
                end_idx: int = (i + 1) * 8
                x_block: np.ndarray = x[start_idx:end_idx]
                
                # Compute local rotation angle (using fixed coefficients a_coeffs)
                phi_local: float = float(np.dot(self.a_coeffs, x_block))
                
                # Compute global rotation angle (using the fixed weight matrix W_global)
                phi_global: float = float(np.dot(self.W_global[i], x))
                
                # Apply the three-step rotation on qubit i
                qml.RY(phi=phi_local, wires=[i])
                qml.RZ(phi=phi_global, wires=[i])
                qml.RY(phi=phi_local, wires=[i])
            
            # Ring entanglement: connect each qubit i to qubit (i+1) mod n_qubits
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # Diagonal entanglement: connect each qubit i to qubit (i+3) mod n_qubits
            for i in range(self.n_qubits):
                diag_qubit: int = (i + 3) % self.n_qubits
                qml.CNOT(wires=[i, diag_qubit])
