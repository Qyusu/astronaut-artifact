import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Refined Hierarchical Split-Global Reuploading with Ladder-Skip Entanglement Feature Map.

    This feature map processes an 80-dimensional input by dividing it into 10 blocks of 8 features each.
    Each block is split into two segments:
      - The first four features yield a local angle φ^(local1) computed as the dot product of these features with fixed coefficients a_j.
      - The last four features yield a local angle φ^(local2) computed as the dot product of these features with fixed coefficients b_j.

    In parallel, the input is split into two halves:
      - The first 40 features compute a global angle φ^(global1) using a fixed 10x40 weight matrix W^(1).
      - The last 40 features compute a global angle φ^(global2) using a fixed 10x40 weight matrix W^(2).

    Each qubit i (with i=0,...,9) then undergoes a sequence of rotations:
      RY(φ^(local1)) → RZ(φ^(global1)) → RY(φ^(local2)) → RZ(φ^(global2)).

    Following the rotations, two layers of entanglement are applied:
      - Ladder entanglement: Applies a CNOT gate between each qubit and its adjacent neighbor (i and (i+1) mod n_qubits).
      - Skip entanglement: Applies a CZ gate between each qubit and the qubit two positions ahead (i and (i+2) mod n_qubits).

    This entire structure is repeated for a specified number of layers (reps) to reupload and fuse local and global information.
    Note: It is advisable to pre-normalize the input data to control the range of rotation angles.
    """

    def __init__(self, 
                 n_qubits: int, 
                 reps: int = 1,
                 a_coeffs: np.ndarray = None, 
                 b_coeffs: np.ndarray = None, 
                 W_global1: np.ndarray = None, 
                 W_global2: np.ndarray = None) -> None:
        """
        Initialize the Refined Hierarchical Split-Global Reuploading with Ladder-Skip Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            reps (int, optional): Number of layers (repetitions) for reuploading. Defaults to 1.
            a_coeffs (np.ndarray, optional): Coefficients for the first local segment (length 4). Defaults to ones.
            b_coeffs (np.ndarray, optional): Coefficients for the second local segment (length 4). Defaults to ones.
            W_global1 (np.ndarray, optional): Global weight matrix for the first half of the input (shape: n_qubits x 40). Defaults to ones.
            W_global2 (np.ndarray, optional): Global weight matrix for the second half of the input (shape: n_qubits x 40). Defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        
        # Total input dimension should be n_qubits * 8 (e.g., 10*8 = 80)
        self.input_dim: int = self.n_qubits * 8

        # Set default coefficients for local rotations if not provided
        if a_coeffs is None:
            self.a_coeffs: np.ndarray = np.ones(4)
        else:
            if a_coeffs.shape[0] != 4:
                raise ValueError("a_coeffs must be a 1D array of length 4.")
            self.a_coeffs = a_coeffs

        if b_coeffs is None:
            self.b_coeffs: np.ndarray = np.ones(4)
        else:
            if b_coeffs.shape[0] != 4:
                raise ValueError("b_coeffs must be a 1D array of length 4.")
            self.b_coeffs = b_coeffs
        
        # Set default global weight matrices if not provided
        # W_global1 and W_global2 should have shape (n_qubits, 40)
        if W_global1 is None:
            self.W_global1: np.ndarray = np.ones((self.n_qubits, 40))
        else:
            if W_global1.shape != (self.n_qubits, 40):
                raise ValueError(f"W_global1 must have shape ({self.n_qubits}, 40).")
            self.W_global1 = W_global1

        if W_global2 is None:
            self.W_global2: np.ndarray = np.ones((self.n_qubits, 40))
        else:
            if W_global2.shape != (self.n_qubits, 40):
                raise ValueError(f"W_global2 must have shape ({self.n_qubits}, 40).")
            self.W_global2 = W_global2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Refined Hierarchical Split-Global Reuploading with Ladder-Skip Entanglement feature map.
        
        For each layer (out of reps), the following operations are applied:
          1. For each qubit i:
             a. Extract the 8 features corresponding to qubit i (from the 80-dimensional input).
             b. Compute local angles:
                φ^(local1) = dot(a_coeffs, x_block_first_half) where x_block_first_half consists of the first 4 features.
                φ^(local2) = dot(b_coeffs, x_block_second_half) where x_block_second_half consists of the last 4 features.
             c. Compute global angles using the full input split into two halves:
                φ^(global1) = dot(W_global1[i], x[0:40])
                φ^(global2) = dot(W_global2[i], x[40:80])
             d. Apply the rotation sequence on qubit i:
                RY(φ^(local1)) → RZ(φ^(global1)) → RY(φ^(local2)) → RZ(φ^(global2))
          2. Apply ladder entanglement: For each qubit i, apply a CNOT gate between qubit i and qubit (i+1) mod n_qubits.
          3. Apply skip entanglement: For each qubit i, apply a CZ gate between qubit i and qubit (i+2) mod n_qubits.
        
        Args:
            x (np.ndarray): Input data array of shape (n_qubits*8,). Expected to be 80-dimensional for n_qubits=10.
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")
        
        # Repeat the encoding and entanglement structure for the specified number of layers
        for layer in range(self.reps):
            # Apply local rotations on each qubit
            for i in range(self.n_qubits):
                block_start: int = i * 8
                block_end: int = block_start + 8
                block: np.ndarray = x[block_start:block_end]
                
                # Split the block into two segments
                local_block_first: np.ndarray = block[0:4]   # First 4 features
                local_block_second: np.ndarray = block[4:8]    # Last 4 features
                
                # Compute local rotation angles
                phi_local1: float = float(np.dot(self.a_coeffs, local_block_first))
                phi_local2: float = float(np.dot(self.b_coeffs, local_block_second))
                
                # Compute global rotation angles
                phi_global1: float = float(np.dot(self.W_global1[i], x[0:40]))
                phi_global2: float = float(np.dot(self.W_global2[i], x[40:80]))
                
                # Apply the rotation sequence on qubit i
                qml.RY(phi=phi_local1, wires=[i])
                qml.RZ(phi=phi_global1, wires=[i])
                qml.RY(phi=phi_local2, wires=[i])
                qml.RZ(phi=phi_global2, wires=[i])
            
            # Ladder entanglement: CNOT between adjacent qubits (modulo n_qubits)
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # Skip entanglement: CZ between qubits two positions apart (modulo n_qubits)
            for i in range(self.n_qubits):
                target = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, target])
