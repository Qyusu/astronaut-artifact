import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Pre-Entanglement Permutation Map.

    This feature map divides the 80-dimensional input (obtained via PCA reduction) into 10 groups of 8 features.
    Over 8 re-uploading layers the circuit applies fixed RX and RY rotations with angles computed as linear functions
    (using scaling factors gamma and delta) of the corresponding feature values. In each layer the following steps occur:
      1. Data encoding: For each qubit (corresponding to one group among the 10 groups), apply an RX rotation with
         angle gamma * feature and an RY rotation with angle delta * feature, where the feature is selected from the group
         according to the layer index.
      2. Pre-entanglement permutation: A fixed cyclic permutation of the qubit labels is executed to reassign the
         qubit ordering, thereby promoting inter-feature mixing.
      3. Local entanglement: A cyclic ring of CNOT gates is applied to couple adjacent qubits and capture short-range correlations.
      4. Global entanglement: CZ gates are applied between qubit pairs as designated by a precomputed correlation matrix
         (S_corr) to capture both strong and moderate correlations.
         By default, if no correlation pairs are provided, the circuit applies CZ gates on all pairs of qubits (i.e., i < j).

    The overall quantum state is given (up to global phase) by:
      |Φ(x)> = ∏_{l=1}^{8} [ U_corr^(l) · U_local^(l) · U_perm^(l) · (⊗_{j=1}^{10} R_y(δ · x_{8(j-1)+l}) R_x(γ · x_{8(j-1)+l}) ) ] |0>^(⊗10)
    where l indexes the layer (with 8 layers) and j indexes the qubit (10 qubits corresponding to 10 groups).
    """
    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, layers: int = 8,
                 corr_pairs: Optional[List[Tuple[int, int]]] = None) -> None:
        """Initialize the Pre-Entanglement Permutation Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input divided into 10 groups of 8 features, n_qubits should be 10.
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            layers (int): Number of re-uploading layers; default is 8.
            corr_pairs (Optional[List[Tuple[int, int]]]): List of qubit index pairs for the global entanglement block.
                If None, defaults to all pairs (i, j) with i < j.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.layers: int = layers
        if corr_pairs is None:
            # Default: all pairs i < j
            self.corr_pairs: List[Tuple[int, int]] = [
                (i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)
            ]
        else:
            self.corr_pairs = corr_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Pre-Entanglement Permutation Map.

        The 80-dimensional input vector x is divided into 10 groups of 8 features. For each layer l (0 ≤ l < 8):
          - For each group j (0 ≤ j < n_qubits), the feature x[8*j + l] is used to encode the data onto the qubit
            associated with group j via an RX and an RY rotation with angles gamma * x[8*j + l] and delta * x[8*j + l], respectively.
          - A fixed cyclic permutation block is applied to reassign the qubit ordering.
          - A local entanglement block (a ring of CNOT gates) is applied to couple adjacent qubits in the permuted order.
          - A global entanglement block applies CZ gates between qubit pairs specified by the correlation matrix.

        Args:
            x (np.ndarray): 1D input array with 80 elements (n_qubits * layers).
        """
        required_features = self.n_qubits * self.layers
        if x.shape[0] != required_features:
            raise ValueError(f"Input data must be of dimension {required_features}, got {x.shape[0]}")

        # Initialize the mapping from logical qubits to physical qubits
        current_mapping = list(range(self.n_qubits))

        # Process each re-uploading layer
        for layer in range(self.layers):
            # Data encoding: apply RX and RY rotations on each qubit using a unique feature from each group
            for qubit in range(self.n_qubits):
                feature_index = 8 * qubit + layer
                # Apply RX rotation with angle gamma * feature value
                qml.RX(phi=self.gamma * x[feature_index], wires=[current_mapping[qubit]])
                # Apply RY rotation with angle delta * feature value
                qml.RY(phi=self.delta * x[feature_index], wires=[current_mapping[qubit]])

            # Pre-entanglement permutation block: perform a fixed cyclic permutation of qubit indices
            current_mapping = current_mapping[1:] + current_mapping[:1]

            # Local entanglement block: apply a cyclic ring of CNOT gates
            for j in range(self.n_qubits):
                qml.CNOT(wires=[current_mapping[j], current_mapping[(j + 1) % self.n_qubits]])

            # Global entanglement block: apply CZ gates based on the precomputed correlation matrix
            for pair in self.corr_pairs:
                qml.CZ(wires=[current_mapping[pair[0]], current_mapping[pair[1]]])
