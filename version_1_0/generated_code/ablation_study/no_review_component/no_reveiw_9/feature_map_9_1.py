import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Enhanced Global-Local Coherent Injection with Interleaved Multi-Phase Dense Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced vector into a quantum state by combining both local and global
    feature injections. The procedure is as follows:

      1. The input vector is divided into 10 equal blocks (8 features per qubit).
         Each block is partitioned into 4 sub-blocks (2 features each) to compute four local angles:
           - θ₍i,1₎ = dot(a1, block[0:2])
           - θ₍i,2₎ = dot(a2, block[2:4])
           - θ₍i,3₎ = dot(a3, block[4:6])
           - θ₍i,4₎ = dot(a4, block[6:8])
         where a1, a2, a3, and a4 are fixed coefficient vectors.

      2. In parallel, three global rotation angles for each qubit are computed using the entire normalized input:
           - φ^(global_pre)   = dot(W_pre[i], x_norm)
           - φ^(global_interm) = dot(W_interm[i], x_norm)
           - φ^(global_post)   = dot(W_post[i], x_norm)
         with W_pre, W_interm, and W_post being fixed weight matrices of shape (n_qubits, 80).

      3. On each qubit i, the following rotation sequence is applied:
           R_y(θ₍i,1₎) → R_z(θ₍i,2₎) → R_y(θ₍i,3₎) → R_z(θ₍i,4₎) → R_y(φ^(global_pre))

      4. A ladder entanglement (U_ladder) is then applied by connecting adjacent qubits using CNOT gates.

      5. Next, an intermediate global injection is performed by applying R_y(φ^(global_interm)) on each qubit.

      6. A cyclic entanglement layer (U_cyclic) follows, connecting qubits i and i+5 modulo n_qubits using CZ gates.

      7. Finally, a post-entanglement global injection is applied via R_y(φ^(global_post)) on each qubit.

      8. The above composite block is repeated for L layers (specified by 'reps') to enhance the expressivity of the circuit.

    Note: Additional error mitigation strategies and adaptive calibration can be integrated externally if desired.

    The feature map is designed to be independent of the number of qubits, although here it will be executed on a 10-qubit simulator.
    """

    def __init__(self,
                 n_qubits: int,
                 reps: int = 1,
                 a1: np.ndarray = None,
                 a2: np.ndarray = None,
                 a3: np.ndarray = None,
                 a4: np.ndarray = None,
                 W_pre: np.ndarray = None,
                 W_interm: np.ndarray = None,
                 W_post: np.ndarray = None) -> None:
        """
        Initialize the Enhanced Global-Local Coherent Injection feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            reps (int, optional): Number of composite layers to apply. Defaults to 1.
            a1 (np.ndarray, optional): Coefficients for θ₍i,1₎ computed from the first 2 features of each block. Shape (2,). Defaults to ones.
            a2 (np.ndarray, optional): Coefficients for θ₍i,2₎ computed from features 3-4 of each block. Shape (2,). Defaults to ones.
            a3 (np.ndarray, optional): Coefficients for θ₍i,3₎ computed from features 5-6 of each block. Shape (2,). Defaults to ones.
            a4 (np.ndarray, optional): Coefficients for θ₍i,4₎ computed from features 7-8 of each block. Shape (2,). Defaults to ones.
            W_pre (np.ndarray, optional): Global weight matrix for φ^(global_pre) of shape (n_qubits, 80). Defaults to ones.
            W_interm (np.ndarray, optional): Global weight matrix for φ^(global_interm) of shape (n_qubits, 80). Defaults to ones.
            W_post (np.ndarray, optional): Global weight matrix for φ^(global_post) of shape (n_qubits, 80). Defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = 8 * self.n_qubits  # Expecting an 80-dimensional input for 10 qubits

        # Fixed coefficients for local rotations; each should be a 1D array of length 2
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

        # Global weight matrices for computing global rotation angles; each of shape (n_qubits, input_dim) i.e., (10, 80)
        expected_shape = (self.n_qubits, self.input_dim)
        self.W_pre: np.ndarray = np.ones(expected_shape) if W_pre is None else W_pre
        if self.W_pre.shape != expected_shape:
            raise ValueError(f"W_pre must have shape {expected_shape}.")

        self.W_interm: np.ndarray = np.ones(expected_shape) if W_interm is None else W_interm
        if self.W_interm.shape != expected_shape:
            raise ValueError(f"W_interm must have shape {expected_shape}.")

        self.W_post: np.ndarray = np.ones(expected_shape) if W_post is None else W_post
        if self.W_post.shape != expected_shape:
            raise ValueError(f"W_post must have shape {expected_shape}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Enhanced Global-Local Coherent Injection feature map.

        For each layer (l = 1, ..., reps), the circuit performs the following steps:
          1. Normalize the 80-dimensional input from [0, 1] to [-1, 1].
          2. For each qubit i (0 to n_qubits-1):
             a. Extract the block of 8 features: block = x_norm[8*i : 8*i+8].
             b. Compute local rotation angles:
                - θ₍i,1₎ = dot(a1, block[0:2])
                - θ₍i,2₎ = dot(a2, block[2:4])
                - θ₍i,3₎ = dot(a3, block[4:6])
                - θ₍i,4₎ = dot(a4, block[6:8])
             c. Compute global rotation angles using the entire x_norm:
                - φ^(global_pre)   = dot(W_pre[i], x_norm)
             d. Apply the rotation sequence on qubit i:
                   R_y(θ₍i,1₎) → R_z(θ₍i,2₎) → R_y(θ₍i,3₎) → R_z(θ₍i,4₎) → R_y(φ^(global_pre))
          3. Apply U_ladder: entangle adjacent qubits using CNOT gates.
          4. For each qubit i, apply an intermediate global injection:
                   R_y(φ^(global_interm)), where φ^(global_interm) = dot(W_interm[i], x_norm).
          5. Apply U_cyclic: entangle qubits i and i+5 modulo n_qubits using CZ gates.
          6. For each qubit i, apply a final global injection:
                   R_y(φ^(global_post)), where φ^(global_post) = dot(W_post[i], x_norm).
          7. Repeat the above composite block for the number of layers (reps).

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")

        # Normalize the input from [0, 1] to [-1, 1]
        x_norm = 2 * x - 1

        for layer in range(self.reps):
            # Step 2: Apply local rotations with global pre-injection
            for i in range(self.n_qubits):
                block = x_norm[i * 8:(i + 1) * 8]
                theta1 = float(np.dot(self.a1, block[0:2]))
                theta2 = float(np.dot(self.a2, block[2:4]))
                theta3 = float(np.dot(self.a3, block[4:6]))
                theta4 = float(np.dot(self.a4, block[6:8]))
                phi_global_pre = float(np.dot(self.W_pre[i], x_norm))

                qml.RY(phi=theta1, wires=[i])
                qml.RZ(phi=theta2, wires=[i])
                qml.RY(phi=theta3, wires=[i])
                qml.RZ(phi=theta4, wires=[i])
                qml.RY(phi=phi_global_pre, wires=[i])
            
            # Step 3: Apply U_ladder: Connect adjacent qubits using CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Step 4: Apply intermediate global injection on each qubit
            for i in range(self.n_qubits):
                phi_global_interm = float(np.dot(self.W_interm[i], x_norm))
                qml.RY(phi=phi_global_interm, wires=[i])
            
            # Step 5: Apply U_cyclic: Entangle qubits separated by 5 using CZ gates
            for i in range(self.n_qubits // 2):
                partner = i + self.n_qubits // 2  # For 10 qubits, connects qubit i with qubit i+5
                qml.CZ(wires=[i, partner])
            
            # Step 6: Apply final global injection on each qubit
            for i in range(self.n_qubits):
                phi_global_post = float(np.dot(self.W_post[i], x_norm))
                qml.RY(phi=phi_global_post, wires=[i])
