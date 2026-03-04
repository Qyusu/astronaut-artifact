import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Dual-Channel Split-Global Reuploading with Dense Ladder and Star Entanglement Feature Map.

    This feature map encodes an 80-dimensional input into 10 qubits by dividing the input into 10 blocks of 8 features each.
    Each block is split into two segments:
      - The first 4 features yield a local angle φ^(local1) via a fixed linear combination
      - The next 4 features yield a local angle φ^(local2) via a fixed linear combination

    Concurrently, the full input is split into two halves to compute two global rotation angles:
      - φ^(global1) is computed from the first 40 features using a fixed weight matrix W_global1 (shape: 10x40).
      - φ^(global2) is computed from the last 40 features using a fixed weight matrix W_global2 (shape: 10x40).

    The rotation sequence on each qubit is applied in the following order:
      R_y(φ^(local1)) → R_z(φ^(global1)) → R_y(φ^(local2)) → R_z(φ^(global2)).

    After local rotations, a dense entanglement network is applied consisting of:
      - Ladder entanglement: CNOT gates connecting adjacent qubits.
      - Star entanglement: CZ gates connecting a designated central qubit (qubit 0) with all other qubits.
      - Optionally, a three-qubit interaction layer using fixed Toffoli (CCNOT) gates for higher-order correlations.

    This entire sequence is repeated for a given number of layers (reps) to reupload and enhance feature interactions.
    It is assumed that the input features are normalized such that the computed rotation angles remain within calibrated ranges.
    """

    def __init__(self,
                 n_qubits: int,
                 reps: int = 1,
                 a_coeffs: np.ndarray = None,
                 b_coeffs: np.ndarray = None,
                 W_global1: np.ndarray = None,
                 W_global2: np.ndarray = None,
                 use_toffoli: bool = False) -> None:
        """
        Initialize the hybrid dual-channel feature map with dense ladder and star entanglement.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            reps (int, optional): Number of layers (repetitions) for the reuploading structure. Defaults to 1.
            a_coeffs (np.ndarray, optional): Coefficients for computing φ^(local1) from the first 4 features of each block. 
                                               Expected shape is (4,). Defaults to an array of ones.
            b_coeffs (np.ndarray, optional): Coefficients for computing φ^(local2) from the last 4 features of each block. 
                                               Expected shape is (4,). Defaults to an array of ones.
            W_global1 (np.ndarray, optional): Weight matrix for computing φ^(global1) from the first 40 features of the input.
                                               Expected shape is (n_qubits, 40). Defaults to an array of ones.
            W_global2 (np.ndarray, optional): Weight matrix for computing φ^(global2) from the last 40 features of the input.
                                               Expected shape is (n_qubits, 40). Defaults to an array of ones.
            use_toffoli (bool, optional): Flag to include an additional three-qubit interaction layer using Toffoli gates. 
                                          Defaults to False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.use_toffoli: bool = use_toffoli

        # Expecting an 80-dimensional input vector, so each qubit gets 8 features
        self.input_dim: int = self.n_qubits * 8  # should be 80

        # Default coefficients for local rotations if not provided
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

        # Global weight matrices for splitting the 80-dimensional input into two halves
        # First half (first 40 features) for global1, second half (last 40 features) for global2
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
        Construct the quantum circuit for the Hybrid Dual-Channel Split-Global Reuploading with Dense Ladder and Star Entanglement feature map.

        For each layer (from reps):
          1. For each qubit i:
             a. Extract a block of 8 features from the input vector.
             b. Compute local rotation angles from the block:
                - φ^(local1) = dot(a_coeffs, block[0:4])
                - φ^(local2) = dot(b_coeffs, block[4:8])
             c. Compute global rotation angles using the full input split in two halves:
                - φ^(global1) = dot(W_global1[i], x[0:40])
                - φ^(global2) = dot(W_global2[i], x[40:80])
             d. Apply the rotation sequence on qubit i:
                R_y(φ^(local1)) → R_z(φ^(global1)) → R_y(φ^(local2)) → R_z(φ^(global2))
          2. Apply ladder entanglement: Connect adjacent qubits using CNOT gates (from qubit i to i+1 for i = 0 to n_qubits-2).
          3. Apply star entanglement: Connect a designated central qubit (qubit 0) to all other qubits using CZ gates.
          4. Optionally, if use_toffoli is True, apply a three-qubit interaction layer using fixed Toffoli gates to capture higher-order correlations.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits*8,). For n_qubits=10, this is an 80-dimensional vector.
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")

        # Repeat the encoding layers as specified by reps
        for layer in range(self.reps):
            # Apply the rotation sequence for each qubit
            for i in range(self.n_qubits):
                # Extract the block of 8 features corresponding to qubit i
                block = x[i * 8:(i + 1) * 8]

                # Compute local angles using fixed linear combinations
                phi_local1 = float(np.dot(self.a_coeffs, block[0:4]))
                phi_local2 = float(np.dot(self.b_coeffs, block[4:8]))

                # Compute global angles from full input splits
                phi_global1 = float(np.dot(self.W_global1[i], x[0:40]))
                phi_global2 = float(np.dot(self.W_global2[i], x[40:80]))

                # Apply the rotation sequence on qubit i
                qml.RY(phi=phi_local1, wires=[i])
                qml.RZ(phi=phi_global1, wires=[i])
                qml.RY(phi=phi_local2, wires=[i])
                qml.RZ(phi=phi_global2, wires=[i])
            
            # Apply ladder entanglement: Connect adjacent qubits using CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply star entanglement: Connect central qubit (assumed to be qubit 0) with all other qubits using CZ gates
            for i in range(1, self.n_qubits):
                qml.CZ(wires=[0, i])
            
            # Optionally, apply an additional three-qubit interaction layer using Toffoli gates
            if self.use_toffoli and self.n_qubits >= 3:
                # For example, for each trio (central, qubit i, qubit i+1) for i=1 to n_qubits-2
                for i in range(1, self.n_qubits - 1):
                    qml.Toffoli(wires=[0, i, i + 1])
