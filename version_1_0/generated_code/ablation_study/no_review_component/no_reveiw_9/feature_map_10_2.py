import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Triple-Overlap Dual-Channel Reuploading with Hyper-Dense Entanglement Feature Map

    This feature map encodes an 80-dimensional input vector (e.g., PCA-reduced from MNIST) by splitting it into 10 blocks of 8 features each.
    For every block (assigned to a qubit), the first four features are combined using fixed coefficients (a) to produce a local rotation angle φ^(local1),
    and the remaining four features yield φ^(local2) via fixed coefficients (b). In parallel, three global rotation angles are determined using overlapping segments:
      • φ^(global1) from features 1–45
      • φ^(global2) from features 36–80
      • φ^(global3) from the entire 80-dimensional input
    A fixed scaling factor, lambda_scaling, is applied to these global angles to mitigate amplitude attenuation.

    The rotation sequence on each qubit is as follows:
      R_y(φ^(local1)) → R_z(lambda_scaling * φ^(global1)) → R_y(φ^(local2)) → R_z(lambda_scaling * φ^(global2)) → R_y(lambda_scaling * φ^(global3))
    After applying these rotations on all qubits, an augmented hyper-dense entanglement operator U_dense_aug is executed. This operator is formed by sequentially applying:
      • Ladder entanglement (connecting adjacent qubits)
      • Skip entanglement (connecting qubits two apart)
      • Diagonal entanglement (connecting qubits three apart)
      • Cyclic entanglement (connecting qubits i and i+5 modulo n_qubits)
    The whole structure is repeated for a predefined number of layers (reps), thereby enhancing multi-scale feature extraction.

    Note: Although the design does not in principle depend on the number of qubits, it is intended for use on a 10-qubit simulator (implying an 80-dimensional input).
    """

    def __init__(self,
                 n_qubits: int,
                 reps: int = 1,
                 a: np.ndarray = None,
                 b: np.ndarray = None,
                 lambda_scaling: float = 1.0,
                 W1: np.ndarray = None,
                 W2: np.ndarray = None,
                 W3: np.ndarray = None) -> None:
        """
        Initialize the Triple-Overlap Dual-Channel Reuploading with Hyper-Dense Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits should be 10.
            reps (int, optional): Number of layers (repetitions) to apply. Defaults to 1.
            a (np.ndarray, optional): Coefficients (length 4) for computing φ^(local1) from the first 4 features in each block. Defaults to ones.
            b (np.ndarray, optional): Coefficients (length 4) for computing φ^(local2) from the last 4 features in each block. Defaults to ones.
            lambda_scaling (float, optional): Fixed scaling factor applied to the global rotation angles. Defaults to 1.0.
            W1 (np.ndarray, optional): Fixed weight matrix for global channel 1 of shape (n_qubits, 45) using features 1–45. Defaults to ones.
            W2 (np.ndarray, optional): Fixed weight matrix for global channel 2 of shape (n_qubits, 45) using features 36–80. Defaults to ones.
            W3 (np.ndarray, optional): Fixed weight matrix for global channel 3 of shape (n_qubits, 80) using all features. Defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = 8 * self.n_qubits  # Expecting an 80-dimensional vector for 10 qubits

        # Local rotation coefficient vectors for each block
        self.a: np.ndarray = np.ones(4) if a is None else a
        if self.a.shape[0] != 4:
            raise ValueError("Parameter 'a' must be a 1D array of length 4.")

        self.b: np.ndarray = np.ones(4) if b is None else b
        if self.b.shape[0] != 4:
            raise ValueError("Parameter 'b' must be a 1D array of length 4.")

        # Scaling parameter for global rotations
        self.lambda_scaling: float = lambda_scaling

        # Global weight matrices
        expected_shape_W1 = (self.n_qubits, 45)  # using features 1–45
        self.W1: np.ndarray = np.ones(expected_shape_W1) if W1 is None else W1
        if self.W1.shape != expected_shape_W1:
            raise ValueError(f"W1 must have shape {expected_shape_W1}.")

        expected_shape_W2 = (self.n_qubits, 45)  # using features 36–80
        self.W2: np.ndarray = np.ones(expected_shape_W2) if W2 is None else W2
        if self.W2.shape != expected_shape_W2:
            raise ValueError(f"W2 must have shape {expected_shape_W2}.")

        expected_shape_W3 = (self.n_qubits, 80)  # using all 80 features
        self.W3: np.ndarray = np.ones(expected_shape_W3) if W3 is None else W3
        if self.W3.shape != expected_shape_W3:
            raise ValueError(f"W3 must have shape {expected_shape_W3}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Triple-Overlap Dual-Channel Reuploading with Hyper-Dense Entanglement feature map.

        For each layer, and for each qubit (associated to a block of 8 features):
          1. Compute local rotation angles:
             φ^(local1) = dot(a, first 4 features of block)
             φ^(local2) = dot(b, last 4 features of block)
          2. Compute global rotation angles using overlapping segments:
             φ^(global1) = dot(W1[i], x_norm[0:45])   # features 1–45
             φ^(global2) = dot(W2[i], x_norm[35:80])  # features 36–80
             φ^(global3) = dot(W3[i], x_norm[0:80])   # all features
             (A fixed scaling factor lambda_scaling multiplies these global angles.)
          3. Apply the five-step rotation sequence to each qubit:
             R_y(φ^(local1)) → R_z(lambda_scaling · φ^(global1)) → R_y(φ^(local2)) → R_z(lambda_scaling · φ^(global2)) → R_y(lambda_scaling · φ^(global3))
          4. Apply the augmented hyper-dense entanglement operator U_dense_aug, which is the sequential application of:
             • Ladder entanglement (adjacent qubits)
             • Skip entanglement (qubits two apart)
             • Diagonal entanglement (qubits three apart)
             • Cyclic entanglement (qubits i and i+5 modulo n_qubits)

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input vector must have dimension {self.input_dim}, but got {x.shape[0]}.")

        # Normalize input from [0, 1] to [-1, 1] for improved numerical stability
        x_norm = 2 * x - 1

        for layer in range(self.reps):
            # 1. Process each qubit/block
            for i in range(self.n_qubits):
                # Extract block of 8 features for qubit i
                block = x_norm[i * 8:(i + 1) * 8]

                # Compute local rotation angles for the block
                phi_local1 = float(np.dot(self.a, block[0:4]))
                phi_local2 = float(np.dot(self.b, block[4:8]))

                # Compute global rotation angles
                phi_global1 = float(np.dot(self.W1[i], x_norm[0:45]))
                phi_global2 = float(np.dot(self.W2[i], x_norm[35:80]))
                phi_global3 = float(np.dot(self.W3[i], x_norm[0:80]))

                # Apply the five-step rotation sequence on qubit i
                qml.RY(phi=phi_local1, wires=[i])
                qml.RZ(phi=self.lambda_scaling * phi_global1, wires=[i])
                qml.RY(phi=phi_local2, wires=[i])
                qml.RZ(phi=self.lambda_scaling * phi_global2, wires=[i])
                qml.RY(phi=self.lambda_scaling * phi_global3, wires=[i])

            # 2. Apply the augmented hyper-dense entanglement operator U_dense_aug
            # a. Ladder entanglement: connect each qubit with its adjacent neighbor
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])

            # b. Skip entanglement: connect each qubit with the qubit two positions ahead
            for i in range(self.n_qubits):
                skip_partner = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, skip_partner])

            # c. Diagonal entanglement: connect each qubit with the qubit three positions ahead
            for i in range(self.n_qubits):
                diag_partner = (i + 3) % self.n_qubits
                qml.CZ(wires=[i, diag_partner])

            # d. Cyclic entanglement: connect qubits i and i+5 modulo n_qubits (to cover long-range interaction)
            for i in range(self.n_qubits // 2):
                cyclic_partner = i + (self.n_qubits // 2)
                qml.CZ(wires=[i, cyclic_partner])
