import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Cascade Global Reuploading with Symmetric Entanglement Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into 10 groups of 8 features.
    For each qubit (assumed one block per qubit), the 8 features are subdivided into four segments of 2 features each.
    These segments are used to compute local rotation angles via fixed linear functions:
        θ(i,1) = sum(a1 * block[0:2])
        θ(i,2) = sum(a2 * block[2:4])
        θ(i,3) = sum(a3 * block[4:6])
        θ(i,4) = sum(a4 * block[6:8])
    In addition, two global rotation angles per qubit are computed using fixed 10×40 weight matrices:
        φ(i)^(global1) = sum(W1[i] * x[0:40])
        φ(i)^(global2) = sum(W2[i] * x[40:80])
    The per-qubit rotation sequence is:
        R_y(θ(i,1)) → R_z(θ(i,2)) → R_y(θ(i,3)) → R_z(θ(i,4)) → R_y(φ(i)^(global1))
    This is followed by an entanglement block:
        • U_ladder: Applies entanglement between adjacent qubits (i and i+1 modulo n_qubits).
        • U_diag: Applies diagonal entanglement connecting qubits with an offset of 3 (i and i+3 modulo n_qubits).
        • Global injection: Applies R_y(φ(i)^(global2)) on each qubit.
        • U_cyclic: Applies cyclic entanglement connecting qubits i and i+5 modulo n_qubits.
    The entire block is repeated for L layers (specified by 'reps').

    Note: Although the design is independent of the number of qubits, it is intended to run on a 10-qubit simulator (i.e., input dimension 80).
    """

    def __init__(self,
                 n_qubits: int,
                 reps: int = 1,
                 a1: np.ndarray = None,
                 a2: np.ndarray = None,
                 a3: np.ndarray = None,
                 a4: np.ndarray = None,
                 alpha1: float = 1.0,
                 alpha2: float = 1.0,
                 W1: np.ndarray = None,
                 W2: np.ndarray = None) -> None:
        """
        Initialize the Cascade Global Reuploading with Symmetric Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10.
            reps (int, optional): Number of layered cycles to apply. Defaults to 1.
            a1 (np.ndarray, optional): Coefficients (length 2) for computing θ(i,1) from the first 2 features of each block.
                                        Defaults to ones.
            a2 (np.ndarray, optional): Coefficients (length 2) for computing θ(i,2) from the next 2 features of each block.
                                        Defaults to ones.
            a3 (np.ndarray, optional): Coefficients (length 2) for computing θ(i,3) from the third segment of each block.
                                        Defaults to ones.
            a4 (np.ndarray, optional): Coefficients (length 2) for computing θ(i,4) from the fourth segment of each block.
                                        Defaults to ones.
            alpha1 (float, optional): Scaling factor for the first global injection angle φ^(global1). Defaults to 1.0.
            alpha2 (float, optional): Scaling factor for the second global injection angle φ^(global2). Defaults to 1.0.
            W1 (np.ndarray, optional): Fixed weight matrix for global channel 1 of shape (n_qubits, 40) using features 1–40.
                                        Defaults to ones if not provided.
            W2 (np.ndarray, optional): Fixed weight matrix for global channel 2 of shape (n_qubits, 40) using features 41–80.
                                        Defaults to ones if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = 8 * self.n_qubits  # e.g., 80 for 10 qubits

        # Local rotation coefficient vectors for each segment (each should be of length 2)
        self.a1: np.ndarray = np.ones(2) if a1 is None else a1
        if self.a1.shape[0] != 2:
            raise ValueError("Parameter 'a1' must be a 1D array of length 2.")

        self.a2: np.ndarray = np.ones(2) if a2 is None else a2
        if self.a2.shape[0] != 2:
            raise ValueError("Parameter 'a2' must be a 1D array of length 2.")

        self.a3: np.ndarray = np.ones(2) if a3 is None else a3
        if self.a3.shape[0] != 2:
            raise ValueError("Parameter 'a3' must be a 1D array of length 2.")

        self.a4: np.ndarray = np.ones(2) if a4 is None else a4
        if self.a4.shape[0] != 2:
            raise ValueError("Parameter 'a4' must be a 1D array of length 2.")

        # Global rotation scaling factors
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2

        # Global weight matrices for computing global rotations
        expected_shape_W1 = (self.n_qubits, 40)
        self.W1: np.ndarray = np.ones(expected_shape_W1) if W1 is None else W1
        if self.W1.shape != expected_shape_W1:
            raise ValueError(f"W1 must have shape {expected_shape_W1}.")

        expected_shape_W2 = (self.n_qubits, 40)
        self.W2: np.ndarray = np.ones(expected_shape_W2) if W2 is None else W2
        if self.W2.shape != expected_shape_W2:
            raise ValueError(f"W2 must have shape {expected_shape_W2}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Cascade Global Reuploading with Symmetric Entanglement feature map.

        The circuit is constructed over L layers. In each layer, for every qubit:
          1. The 80-dimensional input is assumed to be arranged in 10 blocks of 8 features. For each block:
             a. The block is divided into four segments of 2 features each.
             b. Local rotation angles are computed as:
                θ(i,1) = dot(a1, block[0:2])
                θ(i,2) = dot(a2, block[2:4])
                θ(i,3) = dot(a3, block[4:6])
                θ(i,4) = dot(a4, block[6:8])
             c. A first global angle is injected per qubit:
                φ(i)^(global1) = α1 * dot(W1[i], x_norm[0:40])
             d. The following rotation sequence is applied on each qubit i:
                R_y(θ(i,1)) → R_z(θ(i,2)) → R_y(θ(i,3)) → R_z(θ(i,4)) → R_y(φ(i)^(global1))
          2. An entanglement block is then applied:
             a. U_ladder: Ladder entanglement connecting adjacent qubits (i and i+1 modulo n_qubits).
             b. U_diag: Diagonal entanglement connecting qubits with an offset of 3 (i and i+3 modulo n_qubits).
             c. Global injection: For each qubit, compute φ(i)^(global2) = α2 * dot(W2[i], x_norm[40:80]) and apply R_y(φ(i)^(global2)).
             d. U_cyclic: Cyclic entanglement connecting qubits i and i+5 (modulo n_qubits).
          3. This composite block is repeated for the specified number of layers (reps).

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")
        
        # Normalize input from [0, 1] to [-1, 1] for improved numerical stability
        x_norm = 2 * x - 1

        for layer in range(self.reps):
            # 1. Local rotations and first global injection per qubit
            for i in range(self.n_qubits):
                # Extract block of 8 features for qubit i
                block = x_norm[i * 8:(i + 1) * 8]

                # Compute local rotation angles from the four segments (each of 2 features)
                theta1 = float(np.dot(self.a1, block[0:2]))
                theta2 = float(np.dot(self.a2, block[2:4]))
                theta3 = float(np.dot(self.a3, block[4:6]))
                theta4 = float(np.dot(self.a4, block[6:8]))

                # Compute the first global injection angle using the first 40 features
                phi_global1 = float(self.alpha1 * np.dot(self.W1[i], x_norm[0:40]))

                # Apply the local rotations and first global injection on qubit i
                qml.RY(phi=theta1, wires=[i])
                qml.RZ(phi=theta2, wires=[i])
                qml.RY(phi=theta3, wires=[i])
                qml.RZ(phi=theta4, wires=[i])
                qml.RY(phi=phi_global1, wires=[i])

            # 2. Apply ladder entanglement: connect each qubit to its adjacent neighbor (modulo n_qubits)
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # 3. Apply diagonal entanglement: connect each qubit with the qubit at an offset of 3 (modulo n_qubits)
            for i in range(self.n_qubits):
                diag_partner = (i + 3) % self.n_qubits
                qml.CZ(wires=[i, diag_partner])
            
            # 4. Global injection with second global angle: use features 41–80
            for i in range(self.n_qubits):
                phi_global2 = float(self.alpha2 * np.dot(self.W2[i], x_norm[40:80]))
                qml.RY(phi=phi_global2, wires=[i])
            
            # 5. Apply cyclic entanglement: connect qubits i and i+5 modulo n_qubits (unique pairs)
            for i in range(self.n_qubits // 2):
                partner = (i + self.n_qubits // 2) % self.n_qubits
                qml.CZ(wires=[i, partner])
