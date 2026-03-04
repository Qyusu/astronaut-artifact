import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Overlapping Dual-Channel Reuploading with Augmented Dense Entanglement and Parallel Global Paths Feature Map.

    This feature map encodes an 80-dimensional input vector (assumed as 10 blocks of 8 features) into a quantum state. 
    For each qubit, the input block is split into two segments to produce two local rotation angles, while three global rotation 
    angles are computed from overlapping segments of the input. The rotations on each qubit occur in the following order:

        R_y(φ^(local1)) → R_z(φ^(global1)) → R_y(φ^(local2)) → R_z(φ^(global2)) → R_y(φ^(global3))

    The global angles are computed as:
        • φ^(global1) = α1 * Σ (W1[i,j] * x_j) for j from 1 to 45 (python indices 0 to 44)
        • φ^(global2) = α2 * Σ (W2[i,j] * x_j) for j from 36 to 80 (python indices 35 to 79)
        • φ^(global3) = α3 * Σ (W3[i,j] * x_j) for j from 1 to 80 (all features)

    The local angles for qubit i are computed from the i-th block of 8 features as:
        • φ^(local1) = Σ (a[j] * x_block[j]) for j=1,...,4
        • φ^(local2) = Σ (b[j] * x_block[j+4]) for j=1,...,4

    After executing the local and global rotations on all qubits in parallel, an augmented dense entanglement operator is applied:
    
        U_dense_aug = U_cyclic  •  U_star  •  U_skip  •  U_ladder
    
    where:
        • U_ladder connects adjacent qubits
        • U_skip connects qubits two positions apart
        • U_star connects a designated central qubit to all others
        • U_cyclic connects qubits i and i+5 (modulo n_qubits)

    This composite block can be repeated over L layers (specified by 'reps') to enhance the circuit's expressivity.

    Note: This implementation assumes the input is an 80-dimensional vector and, by default, n_qubits=10.
    """

    def __init__(self,
                 n_qubits: int,
                 reps: int = 1,
                 a: np.ndarray = None,
                 b: np.ndarray = None,
                 alpha1: float = 1.0,
                 alpha2: float = 1.0,
                 alpha3: float = 1.0,
                 W1: np.ndarray = None,
                 W2: np.ndarray = None,
                 W3: np.ndarray = None) -> None:
        """
        Initialize the Overlapping Dual-Channel Reuploading feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10.
            reps (int, optional): Number of composite layers to apply. Defaults to 1.
            a (np.ndarray, optional): Coefficient vector (length 4) for computing φ^(local1) from the first 4 features of each block.
                                      Defaults to ones.
            b (np.ndarray, optional): Coefficient vector (length 4) for computing φ^(local2) from the last 4 features of each block.
                                      Defaults to ones.
            alpha1 (float, optional): Scaling factor for the global rotation φ^(global1). Defaults to 1.0.
            alpha2 (float, optional): Scaling factor for the global rotation φ^(global2). Defaults to 1.0.
            alpha3 (float, optional): Scaling factor for the global rotation φ^(global3). Defaults to 1.0.
            W1 (np.ndarray, optional): Fixed weight matrix for global channel 1 of shape (n_qubits, 45).
                                         Defaults to ones if not provided.
            W2 (np.ndarray, optional): Fixed weight matrix for global channel 2 of shape (n_qubits, 45).
                                         Defaults to ones if not provided.
            W3 (np.ndarray, optional): Fixed weight matrix for global channel 3 of shape (n_qubits, 8*n_qubits) i.e. (n_qubits, 80).
                                         Defaults to ones if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = 8 * self.n_qubits  # Expected input dimension, e.g., 80 for 10 qubits

        # Local rotation coefficient vectors
        self.a: np.ndarray = np.ones(4) if a is None else a
        if self.a.shape[0] != 4:
            raise ValueError("Parameter 'a' must be a 1D array of length 4.")

        self.b: np.ndarray = np.ones(4) if b is None else b
        if self.b.shape[0] != 4:
            raise ValueError("Parameter 'b' must be a 1D array of length 4.")

        # Global rotation scaling factors
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.alpha3: float = alpha3

        # Global weight matrices
        # For φ^(global1): uses first 45 features (indices 0 to 44)
        expected_shape_W1 = (self.n_qubits, 45)
        self.W1: np.ndarray = np.ones(expected_shape_W1) if W1 is None else W1
        if self.W1.shape != expected_shape_W1:
            raise ValueError(f"W1 must have shape {expected_shape_W1}.")

        # For φ^(global2): uses features 36 to 80 (indices 35 to 79, 45 elements)
        expected_shape_W2 = (self.n_qubits, 45)
        self.W2: np.ndarray = np.ones(expected_shape_W2) if W2 is None else W2
        if self.W2.shape != expected_shape_W2:
            raise ValueError(f"W2 must have shape {expected_shape_W2}.")

        # For φ^(global3): uses all features (80 elements if n_qubits is 10)
        expected_shape_W3 = (self.n_qubits, self.input_dim)
        self.W3: np.ndarray = np.ones(expected_shape_W3) if W3 is None else W3
        if self.W3.shape != expected_shape_W3:
            raise ValueError(f"W3 must have shape {expected_shape_W3}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The procedure for each layer (l = 1, ..., reps) is as follows:
          1. Normalize the 80-dimensional input (assumed in the range [0, 1]) to [-1, 1].
          2. For each qubit i (0 to n_qubits-1):
             a. Extract the block of 8 features: block = x_norm[8*i : 8*i+8].
             b. Compute local rotation angles:
                - φ^(local1) = dot(a, block[0:4])
                - φ^(local2) = dot(b, block[4:8])
             c. Compute global rotation angles from overlapping segments:
                - φ^(global1) = α1 * dot(W1[i], x_norm[0:45])
                - φ^(global2) = α2 * dot(W2[i], x_norm[35:80])
                - φ^(global3) = α3 * dot(W3[i], x_norm)
             d. Apply the rotation sequence on qubit i:
                   R_y(φ^(local1)) → R_z(φ^(global1)) → R_y(φ^(local2)) → R_z(φ^(global2)) → R_y(φ^(global3))
          3. Apply the augmented dense entanglement operator U_dense_aug composed of:
             - U_ladder: entangle adjacent qubits
             - U_skip: entangle qubits two positions apart
             - U_star: entangle a central qubit with all others
             - U_cyclic: entangle qubits i and i+5 (modulo n_qubits)
          4. Repeat the above composite block for the number of layers (reps).

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")

        # Normalize input from [0, 1] to [-1, 1]
        x_norm = 2 * x - 1

        for layer in range(self.reps):
            # 1. Apply per-qubit rotations
            for i in range(self.n_qubits):
                # Extract the i-th block of 8 features
                block = x_norm[i * 8:(i + 1) * 8]

                # Local rotations computed from block segments
                phi_local1 = float(np.dot(self.a, block[0:4]))
                phi_local2 = float(np.dot(self.b, block[4:8]))

                # Global rotations computed from overlapping segments
                phi_global1 = float(self.alpha1 * np.dot(self.W1[i], x_norm[0:45]))
                phi_global2 = float(self.alpha2 * np.dot(self.W2[i], x_norm[35:80]))
                phi_global3 = float(self.alpha3 * np.dot(self.W3[i], x_norm))

                # Apply rotations in sequence on qubit i
                qml.RY(phi=phi_local1, wires=[i])
                qml.RZ(phi=phi_global1, wires=[i])
                qml.RY(phi=phi_local2, wires=[i])
                qml.RZ(phi=phi_global2, wires=[i])
                qml.RY(phi=phi_global3, wires=[i])
            
            # 2. Apply the augmented dense entanglement operator U_dense_aug
            # U_ladder: Connect adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # U_skip: Connect qubits two positions apart
            for i in range(self.n_qubits - 2):
                qml.CZ(wires=[i, i + 2])
            
            # U_star: Connect a central qubit to all other qubits
            center = self.n_qubits // 2
            for i in range(self.n_qubits):
                if i != center:
                    qml.CZ(wires=[center, i])
            
            # U_cyclic: Connect qubits i and i+5 (mod n_qubits)
            for i in range(self.n_qubits // 2):
                partner = (i + self.n_qubits // 2) % self.n_qubits
                qml.CZ(wires=[i, partner])
