import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed can be added here


class BlockRotationRingFeatureMap(BaseFeatureMap):
    """
    Block-Rotation Ring Feature Map.

    This feature map partitions an 80-dimensional input into groups corresponding to qubits and 
    applies a sequence of single-qubit rotations followed by a ring entanglement layer. For each qubit, 
    the circuit applies:
      - A first RZ rotation with angle computed as a weighted sum of features
      - An RX rotation with a different set of predetermined linear coefficients
      - A second RZ rotation with yet another set of predetermined coefficients
    After applying local rotations to all qubits, a ring entangling layer using controlled-Z (CZ) gates 
    is applied, connecting each qubit to its neighbor in a cyclic fashion.

    The rotation angles on each qubit are computed as follows:
      angle = sum_{k=0}^{group_size-1} (coefficient * scaling_factor * x_feature)
    where the scaling factors can be interpreted as s_{j,k} = alpha * lambda_{8j+k} if PCA eigenvalues were provided.
    In this implementation, if eigenvalues are not given, a fixed scaling factor (alpha) is used for all features.
    """

    def __init__(self, n_qubits: int = 10, 
                 a_coeff: np.ndarray = None, 
                 b_coeff: np.ndarray = None, 
                 c_coeff: np.ndarray = None, 
                 alpha: float = 1.0) -> None:
        """
        Initialize the Block-Rotation Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10. Must evenly divide 80 features.
            a_coeff (np.ndarray, optional): Coefficients for the first RZ rotation. 
                Expected shape is (n_qubits, group_size). If None, defaults to an array of ones.
            b_coeff (np.ndarray, optional): Coefficients for the RX rotation. 
                Expected shape is (n_qubits, group_size). If None, defaults to an array of 2's.
            c_coeff (np.ndarray, optional): Coefficients for the second RZ rotation. 
                Expected shape is (n_qubits, group_size). If None, defaults to an array of 1.5's.
            alpha (float, optional): Normalization constant used to compute scaling factors. 
                Defaults to 1.0. In a full implementation with PCA eigenvalues, scaling factors may be 
                computed as alpha multiplied by the eigenvalues.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 features.")
        self.group_size = total_features // self.n_qubits

        # Initialize predetermined linear coefficients if not provided
        if a_coeff is None:
            # Default: all ones for the first RZ rotation
            self.a_coeff = np.ones((self.n_qubits, self.group_size))
        else:
            self.a_coeff = a_coeff

        if b_coeff is None:
            # Default: all 2's for the RX rotation
            self.b_coeff = 2.0 * np.ones((self.n_qubits, self.group_size))
        else:
            self.b_coeff = b_coeff

        if c_coeff is None:
            # Default: all 1.5's for the second RZ rotation
            self.c_coeff = 1.5 * np.ones((self.n_qubits, self.group_size))
        else:
            self.c_coeff = c_coeff

        # Compute scaling factors: s_{j,k} = alpha * eigenvalue.
        # Here, since PCA eigenvalues are not provided, we use a fixed scaling factor alpha for all features.
        self.scaling_factors = alpha * np.ones((self.n_qubits, self.group_size))

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the Block-Rotation Ring Feature Map.

        The 80-dimensional input vector is partitioned into groups based on the number of qubits.
        For each qubit, three local rotations are applied with angles computed as a linear combination
        of the group features, followed by a ring entanglement layer implemented with CZ gates.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.n_qubits * self.group_size:
            raise ValueError(f"Input x must have length {self.n_qubits * self.group_size}.")

        # Apply local single-qubit rotations
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = (j + 1) * self.group_size
            group_features = x[start_idx:end_idx]

            # Compute rotation angles using the predetermined coefficients and scaling factors
            angle_rz1 = np.sum(self.a_coeff[j, :] * self.scaling_factors[j, :] * group_features)
            angle_rx  = np.sum(self.b_coeff[j, :] * self.scaling_factors[j, :] * group_features)
            angle_rz2 = np.sum(self.c_coeff[j, :] * self.scaling_factors[j, :] * group_features)

            # Apply the sequence: RZ -> RX -> RZ
            qml.RZ(phi=angle_rz1, wires=[j])
            qml.RX(phi=angle_rx, wires=[j])
            qml.RZ(phi=angle_rz2, wires=[j])

        # Apply a ring entanglement layer using controlled-Z (CZ) gates connecting each qubit to its neighbor
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
