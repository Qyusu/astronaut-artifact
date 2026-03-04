import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Dual-Channel Reuploading with Expanded Composite Dense Entanglement Feature Map.
    
    This feature map implements a dual-channel reuploading strategy whereby an 80-dimensional input is first normalized
    to map its values from [0, 1] to [-1, 1]. The normalized input is split into 10 blocks (8 features per qubit). Each block
    is divided into two halves:
      - The first 4 features are linearly combined (using fixed weights 'a') to yield the local rotation angle φ^(local1).
      - The last 4 features are combined (using fixed weights 'b') to yield the local rotation angle φ^(local2).
    
    In parallel, the complete normalized input is segmented into two overlapping parts:
      - The first segment uses features 1–45 (indices 0 to 44) to compute a global rotation angle φ^(global1) via a fixed weight
        matrix W_global1 (of shape (n_qubits, 45)).
      - The second segment uses features 36–80 (indices 35 to 79) to compute a global rotation angle φ^(global2) via another
        fixed weight matrix W_global2 (of shape (n_qubits, 45)).
    
    Each qubit then undergoes the rotation sequence:
        R_y(φ^(local1)) → R_z(φ^(global1)) → R_y(φ^(local2)) → R_z(φ^(global2)).
    
    To couple the encoded features, a composite dense entanglement operator U_dense is applied. U_dense is constructed as:
        U_dense = U_star • U_skip • U_ladder,
    where:
        - U_ladder connects adjacent qubits using CNOT gates,
        - U_skip connects qubits that are two positions apart using CZ gates,
        - U_star connects a central qubit (qubit 0) to all other qubits using CNOT gates.
    
    The entire layer (local rotations followed by U_dense) is repeated 'reps' times to achieve reuploading of the features.
    
    Note:
      - The input vector must have dimension 80.
      - The fixed weights (a, b) and global weight matrices (W_global1, W_global2) are non‐trainable.
    """

    def __init__(self, 
                 n_qubits: int, 
                 reps: int = 1,
                 a: np.ndarray = None, 
                 b: np.ndarray = None, 
                 W_global1: np.ndarray = None, 
                 W_global2: np.ndarray = None) -> None:
        """
        Initialize the Hybrid Dual-Channel Reuploading with Expanded Composite Dense Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            reps (int, optional): Number of composite layers (repetitions) to apply. Defaults to 1.
            a (np.ndarray, optional): Fixed weights for the first 4 features of each 8-feature block (local channel 1).
                                        Expected shape is (4,). Defaults to an array of ones.
            b (np.ndarray, optional): Fixed weights for the last 4 features of each 8-feature block (local channel 2).
                                        Expected shape is (4,). Defaults to an array of ones.
            W_global1 (np.ndarray, optional): Fixed weight matrix for computing φ^(global1) from the first 45 features.
                                               Expected shape is (n_qubits, 45). Defaults to an array of ones.
            W_global2 (np.ndarray, optional): Fixed weight matrix for computing φ^(global2) from the last 45 features (features 36–80).
                                               Expected shape is (n_qubits, 45). Defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = 8 * self.n_qubits  # Expecting an 80-dimensional input for 10 qubits

        # Fixed weights for local rotations
        self.a: np.ndarray = np.ones(4) if a is None else a
        if self.a.shape[0] != 4:
            raise ValueError("Parameter 'a' must be a 1D array of length 4.")

        self.b: np.ndarray = np.ones(4) if b is None else b
        if self.b.shape[0] != 4:
            raise ValueError("Parameter 'b' must be a 1D array of length 4.")

        # Global weight matrices for computing global rotations
        # For φ^(global1): using features indices 0 to 44 (i.e. 45 features)
        expected_shape = (self.n_qubits, 45)
        self.W_global1: np.ndarray = np.ones(expected_shape) if W_global1 is None else W_global1
        if self.W_global1.shape != expected_shape:
            raise ValueError(f"W_global1 must have shape {expected_shape}.")

        # For φ^(global2): using features indices 35 to 79 (45 features)
        self.W_global2: np.ndarray = np.ones(expected_shape) if W_global2 is None else W_global2
        if self.W_global2.shape != expected_shape:
            raise ValueError(f"W_global2 must have shape {expected_shape}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Dual-Channel Reuploading with Expanded Composite Dense Entanglement feature map.

        The circuit performs the following steps for each layer (l = 1, ..., reps):
          1. Normalize the 80-dimensional input (mapping [0, 1] to [-1, 1]).
          2. For each qubit i (0 to n_qubits-1):
             a. Extract the block of 8 features: block = x_norm[8*i : 8*(i+1)].
             b. Compute local rotations:
                - φ^(local1) = dot(a, block[0:4])
                - φ^(local2) = dot(b, block[4:8])
             c. Compute global rotations:
                - φ^(global1) = dot(W_global1[i], x_norm[0:45]) from the first 45 features
                - φ^(global2) = dot(W_global2[i], x_norm[35:80]) from the overlapping segment (features 36–80)
             d. Apply the rotation sequence on qubit i:
                   R_y(φ^(local1)) → R_z(φ^(global1)) → R_y(φ^(local2)) → R_z(φ^(global2)).
          3. Apply the composite dense entanglement operator U_dense defined as:
                a. U_ladder: Connect adjacent qubits using CNOT gates.
                b. U_skip: Connect qubits two positions apart using CZ gates.
                c. U_star: Connect a central qubit (qubit 0) to all other qubits using CNOT gates.
          4. Repeat the above for the specified number of layers (reps) to enable reuploading.

        Args:
            x (np.ndarray): Input data array of shape (80,). 
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")

        # Normalize the input from [0, 1] to [-1, 1]
        x_norm = 2 * x - 1

        for layer in range(self.reps):
            # Step 1: Apply local and global rotations for each qubit
            for i in range(self.n_qubits):
                # Extract block of 8 features for qubit i
                block = x_norm[i * 8:(i + 1) * 8]

                # Compute local rotation angles
                phi_local1 = float(np.dot(self.a, block[0:4]))
                phi_local2 = float(np.dot(self.b, block[4:8]))

                # Compute global rotation angles
                # For φ^(global1), use features 1–45 (indices 0 to 44)
                phi_global1 = float(np.dot(self.W_global1[i], x_norm[0:45]))
                # For φ^(global2), use features 36–80 (indices 35 to 79)
                phi_global2 = float(np.dot(self.W_global2[i], x_norm[35:80]))

                # Apply the rotation sequence on qubit i
                qml.RY(phi=phi_local1, wires=[i])
                qml.RZ(phi=phi_global1, wires=[i])
                qml.RY(phi=phi_local2, wires=[i])
                qml.RZ(phi=phi_global2, wires=[i])

            # Step 2: Apply the composite dense entanglement operator U_dense
            # U_ladder: Connect adjacent qubits with CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # U_skip: Connect qubits two positions apart using CZ gates
            for i in range(self.n_qubits):
                partner = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, partner])

            # U_star: Star entanglement with qubit 0 as the central qubit
            for i in range(1, self.n_qubits):
                qml.CNOT(wires=[0, i])
