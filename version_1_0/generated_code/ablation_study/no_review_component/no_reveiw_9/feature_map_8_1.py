import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Post-Entanglement Global Injection with Multi-Scale Reuploading Feature Map.

    This feature map encodes an 80-dimensional input into qubits by dividing the input into non-overlapping blocks of 8 features per qubit.
    For each qubit (assumed to be 10 for an 80-dimensional input):
      - The 8 features are partitioned into four sub-blocks (each of 2 features).
      - Local rotation angles are computed as fixed linear combinations:
            θ₍i,1₎ = dot(a1, first two features)
            θ₍i,2₎ = dot(a2, next two features)
            θ₍i,3₎ = dot(a3, following two features)
            θ₍i,4₎ = dot(a4, last two features)
      - A first global angle is computed as φ^(global1) = dot(W_global1[i], x) (with x being the full 80-dimensional input),
        and applied as R_y(γ^(1) · φ^(global1)).

    Then entanglement is introduced using:
      - A ladder entanglement layer (using CNOT gates between adjacent qubits).
      - A cyclic entanglement layer (using CZ gates connecting qubit i and qubit (i + n_qubits/2) modulo n_qubits).

    Finally, a post-entanglement global injection is implemented by applying an additional R_y rotation
    with angle γ^(2) · φ^(global2), where φ^(global2) = dot(W_global2[i], x).

    The entire composite layer is repeated for a given number of layers (reps) to achieve multi-scale reuploading.
    
    Note:
      - The input vector must have dimension n_qubits * 8 (80 for 10 qubits).
      - The coefficients (a1, a2, a3, a4) and global weight matrices (W_global1, W_global2) are fixed and non-trainable.
    """

    def __init__(self,
                 n_qubits: int,
                 reps: int = 1,
                 a1: np.ndarray = None,
                 a2: np.ndarray = None,
                 a3: np.ndarray = None,
                 a4: np.ndarray = None,
                 W_global1: np.ndarray = None,
                 W_global2: np.ndarray = None,
                 gamma1: float = 1.0,
                 gamma2: float = 1.0) -> None:
        """
        Initialize the Post-Entanglement Global Injection with Multi-Scale Reuploading feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            reps (int, optional): Number of layers (repetitions) of the composite structure. Defaults to 1.
            a1 (np.ndarray, optional): Coefficients for computing θ₍i,1₎ from the first 2 features of each block (shape (2,)).
                                        Defaults to an array of ones.
            a2 (np.ndarray, optional): Coefficients for computing θ₍i,2₎ from features 3-4 of each block (shape (2,)).
                                        Defaults to an array of ones.
            a3 (np.ndarray, optional): Coefficients for computing θ₍i,3₎ from features 5-6 of each block (shape (2,)).
                                        Defaults to an array of ones.
            a4 (np.ndarray, optional): Coefficients for computing θ₍i,4₎ from features 7-8 of each block (shape (2,)).
                                        Defaults to an array of ones.
            W_global1 (np.ndarray, optional): Weight matrix for global angle φ^(global1) (shape (n_qubits, n_qubits*8)).
                                              Defaults to an array of ones.
            W_global2 (np.ndarray, optional): Weight matrix for global angle φ^(global2) (shape (n_qubits, n_qubits*8)).
                                              Defaults to an array of ones.
            gamma1 (float, optional): Scaling factor for the first global injection. Defaults to 1.0.
            gamma2 (float, optional): Scaling factor for the post-entanglement global injection. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = self.n_qubits * 8  # Expecting an 80-dimensional input for 10 qubits

        # Set local rotation coefficients for each sub-block (each of length 2)
        self.a1 = np.ones(2) if a1 is None else a1
        if self.a1.shape[0] != 2:
            raise ValueError("a1 must be a 1D array of length 2.")

        self.a2 = np.ones(2) if a2 is None else a2
        if self.a2.shape[0] != 2:
            raise ValueError("a2 must be a 1D array of length 2.")

        self.a3 = np.ones(2) if a3 is None else a3
        if self.a3.shape[0] != 2:
            raise ValueError("a3 must be a 1D array of length 2.")

        self.a4 = np.ones(2) if a4 is None else a4
        if self.a4.shape[0] != 2:
            raise ValueError("a4 must be a 1D array of length 2.")

        # Global weight matrices for computing the global angles from the full input
        # Expected shape: (n_qubits, n_qubits*8) i.e. (10, 80) for 10 qubits
        default_shape = (self.n_qubits, self.input_dim)
        self.W_global1 = np.ones(default_shape) if W_global1 is None else W_global1
        if self.W_global1.shape != default_shape:
            raise ValueError(f"W_global1 must have shape {default_shape}.")

        self.W_global2 = np.ones(default_shape) if W_global2 is None else W_global2
        if self.W_global2.shape != default_shape:
            raise ValueError(f"W_global2 must have shape {default_shape}.")

        self.gamma1: float = gamma1
        self.gamma2: float = gamma2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Post-Entanglement Global Injection with Multi-Scale Reuploading feature map.

        The circuit is built in the following steps for each layer (l = 1, ..., reps):
          1. For each qubit i (0 to n_qubits-1):
             a. Extract the block of 8 features: x_block = x[8*i : 8*(i+1)].
             b. Partition the block into four sub-blocks (each of 2 features) and compute:
                - θ₍i,1₎ = dot(a1, x_block[0:2])
                - θ₍i,2₎ = dot(a2, x_block[2:4])
                - θ₍i,3₎ = dot(a3, x_block[4:6])
                - θ₍i,4₎ = dot(a4, x_block[6:8])
             c. Compute the first global angle: φ^(global1) = dot(W_global1[i], x).
             d. Apply the local rotation sequence on qubit i:
                   R_y(θ₍i,1₎) → R_z(θ₍i,2₎) → R_y(θ₍i,3₎) → R_z(θ₍i,4₎) → R_y(γ1 · φ^(global1)).
          2. Apply ladder entanglement: For adjacent qubits (i to i+1), apply a CNOT gate.
          3. Apply cyclic entanglement: For each qubit, entangle it with the qubit at position (i + n_qubits/2) modulo n_qubits using a CZ gate.
             (For even n_qubits, this is applied for i = 0 to n_qubits/2 - 1.)
          4. For each qubit i, compute the second global angle: φ^(global2) = dot(W_global2[i], x) and apply post-entanglement
             global injection via R_y(γ2 · φ^(global2)).

        Args:
            x (np.ndarray): Input data array of shape (n_qubits*8,). For n_qubits=10, this is an 80-dimensional vector.
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")

        # Repeat the full encoding layer for the specified number of repetitions (reuploading layers)
        for layer in range(self.reps):
            # Step 1: Apply local rotations and first global injection
            for i in range(self.n_qubits):
                # Extract block of 8 features for qubit i
                block = x[i * 8:(i + 1) * 8]

                # Compute local rotation angles from 4 sub-blocks (each with 2 features)
                theta_1 = float(np.dot(self.a1, block[0:2]))
                theta_2 = float(np.dot(self.a2, block[2:4]))
                theta_3 = float(np.dot(self.a3, block[4:6]))
                theta_4 = float(np.dot(self.a4, block[6:8]))

                # Compute the first global angle for qubit i
                phi_global1 = float(np.dot(self.W_global1[i], x))

                # Apply the local rotation sequence followed by the first global injection
                qml.RY(phi=theta_1, wires=[i])
                qml.RZ(phi=theta_2, wires=[i])
                qml.RY(phi=theta_3, wires=[i])
                qml.RZ(phi=theta_4, wires=[i])
                qml.RY(phi=self.gamma1 * phi_global1, wires=[i])

            # Step 2: Ladder entanglement: Connect adjacent qubits with CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # Step 3: Cyclic entanglement: Connect qubit i with qubit (i + n_qubits/2) mod n_qubits using CZ gates
            if self.n_qubits % 2 == 0:
                half = self.n_qubits // 2
                for i in range(half):
                    qml.CZ(wires=[i, i + half])
            else:
                # For odd number of qubits, avoid duplicate connections
                for i in range(self.n_qubits):
                    partner = (i + self.n_qubits // 2) % self.n_qubits
                    if i < partner:
                        qml.CZ(wires=[i, partner])

            # Step 4: Post-entanglement global injection
            for i in range(self.n_qubits):
                phi_global2 = float(np.dot(self.W_global2[i], x))
                qml.RY(phi=self.gamma2 * phi_global2, wires=[i])
