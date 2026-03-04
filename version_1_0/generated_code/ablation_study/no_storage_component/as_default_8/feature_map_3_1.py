import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TrioRotationWithTripleSkipEntanglementFeatureMap(BaseFeatureMap):
    """
    Trio Rotation with Triple Skip Entanglement Feature Map.

    This feature map reorders 80 PCA-reduced features using a composite metric that normalizes PCA eigenvalue
    magnitudes alongside pairwise correlation measures. The reordered features are uniformly distributed among
    the qubits using a modulo-based assignment (8 features per qubit in a 10-qubit system).

    For encoding, each qubit undergoes a fixed three-axis rotation sequence:
      - RX, followed by RY, and then RZ. 
    Each rotation angle is computed as a non-trainable linear function of the corresponding feature,
    scaled with precomputed statistical factors (gamma_x, gamma_y, gamma_z) to ensure optimal rotation ranges
    for NISQ devices.

    To capture multi-scale correlations, the circuit employs a three-layer entanglement structure:
      1. A cyclic chain of CZ gates that entangles adjacent qubits (U_chain).
      2. A skip layer connecting qubits separated by two positions (U_skip2).
      3. A further skip layer linking qubits offset by three (U_skip3).

    The overall circuit is given by:
      |Φ(x)⟩ = U_skip3 U_skip2 U_chain ⨂_{j=0}^{9} \Biggl[ \prod_{k=1}^{8} 
                R_X(γ_{j,k}^{X} · x_{σ(j+10·(k-1))}) R_Y(γ_{j,k}^{Y} · x_{σ(j+10·(k-1))}) R_Z(γ_{j,k}^{Z} · x_{σ(j+10·(k-1))}) \Biggr] |0⟩^{⊗10}
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 gamma_x: np.ndarray = None, 
                 gamma_y: np.ndarray = None, 
                 gamma_z: np.ndarray = None, 
                 permutation: np.ndarray = None) -> None:
        """
        Initialize the Trio Rotation with Triple Skip Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. Must evenly divide 80 features.
            gamma_x (np.ndarray, optional): A 2D array of shape (n_qubits, group_size) containing the scaling factors for
                the RX rotations. If None, defaults to an array of ones.
            gamma_y (np.ndarray, optional): A 2D array of shape (n_qubits, group_size) containing the scaling factors for
                the RY rotations. If None, defaults to an array of ones.
            gamma_z (np.ndarray, optional): A 2D array of shape (n_qubits, group_size) containing the scaling factors for
                the RZ rotations. If None, defaults to an array of ones.
            permutation (np.ndarray, optional): A 1D array of length 80 representing a permutation of feature indices used
                to reorder the input features based on a composite metric. If None, a default interleaved permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        total_features: int = 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80 features.")
        self.group_size: int = total_features // self.n_qubits  # This will be 8 for 10 qubits

        # Initialize the scaling factors for the RX rotations
        if gamma_x is None:
            self.gamma_x = np.ones((self.n_qubits, self.group_size))
        else:
            if gamma_x.shape != (self.n_qubits, self.group_size):
                raise ValueError(f"gamma_x must have shape ({self.n_qubits}, {self.group_size}).")
            self.gamma_x = gamma_x

        # Initialize the scaling factors for the RY rotations
        if gamma_y is None:
            self.gamma_y = np.ones((self.n_qubits, self.group_size))
        else:
            if gamma_y.shape != (self.n_qubits, self.group_size):
                raise ValueError(f"gamma_y must have shape ({self.n_qubits}, {self.group_size}).")
            self.gamma_y = gamma_y

        # Initialize the scaling factors for the RZ rotations
        if gamma_z is None:
            self.gamma_z = np.ones((self.n_qubits, self.group_size))
        else:
            if gamma_z.shape != (self.n_qubits, self.group_size):
                raise ValueError(f"gamma_z must have shape ({self.n_qubits}, {self.group_size}).")
            self.gamma_z = gamma_z

        # Initialize the permutation vector for reordering features
        if permutation is None:
            # Default permutation: interleaved distribution of features
            # Reshape a sequence [0,...,79] into (group_size, n_qubits) and then transpose and flatten
            self.permutation = np.arange(total_features).reshape(self.group_size, self.n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Trio Rotation with Triple Skip Entanglement Feature Map.

        The 80-dimensional input vector x is first reordered based on the provided permutation vector. It is then
        distributed among the qubits in a modulo fashion so that qubit j receives the features:
          x[σ(j)], x[σ(j+10)], x[σ(j+20)], ..., x[σ(j+70)].
        Each qubit applies a trio of rotations:
          - RX with angle = gamma_x[j, k] * feature_value
          - RY with angle = gamma_y[j, k] * feature_value
          - RZ with angle = gamma_z[j, k] * feature_value
        for each of its assigned features (k = 0,...,group_size-1).

        Following the rotation layers, three entanglement layers are applied:
          1. A cyclic chain of CZ gates entangles adjacent qubits (U_chain).
          2. A skip entanglement layer connects qubits separated by 2 positions (U_skip2).
          3. A further skip entanglement layer connects qubits separated by 3 positions (U_skip3).

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        total_features: int = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Reorder the input features using the permutation vector
        x_reordered = x[self.permutation]

        # Apply the trio of rotations on each qubit
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                feature_index = j + self.n_qubits * k
                feature_value = x_reordered[feature_index]
                
                # Apply RX rotation
                angle_rx = self.gamma_x[j, k] * feature_value
                qml.RX(phi=angle_rx, wires=[j])
                
                # Apply RY rotation
                angle_ry = self.gamma_y[j, k] * feature_value
                qml.RY(phi=angle_ry, wires=[j])
                
                # Apply RZ rotation
                angle_rz = self.gamma_z[j, k] * feature_value
                qml.RZ(phi=angle_rz, wires=[j])

        # Apply the three-layer entanglement structure
        
        # 1. Cyclic chain entanglement: CZ gates between adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
        
        # 2. Skip entanglement layer with offset 2: CZ between qubit j and (j+2) mod n_qubits
        for j in range(self.n_qubits):
            skip2_qubit = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, skip2_qubit])
        
        # 3. Skip entanglement layer with offset 3: CZ between qubit j and (j+3) mod n_qubits
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])
