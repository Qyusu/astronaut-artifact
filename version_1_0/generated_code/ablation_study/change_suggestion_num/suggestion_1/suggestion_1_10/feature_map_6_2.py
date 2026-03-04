import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Sparse Permutation Cyclic Map feature map.

    This feature map segments an 80-dimensional input vector into 8 sequential layers (each with 10 features).
    In each layer, 10 features (one per qubit) are encoded using fixed RZ and RX rotations with scaling factors beta and alpha,
    respectively. Then, a local entanglement block is applied by means of a cyclic ring of CZ gates, followed by a global
    entanglement block that applies CZ gates between qubit pairs specified by a precomputed correlation matrix.
    A single deterministic permutation block (implemented as a reordering of qubit indices) is applied between the
    4th and 5th layers to promote diverse inter-layer feature mixing while preserving the fidelity of early local correlations.

    The overall circuit structure is given by:
      |Φ(x)> = (∏_{l=1}^{4} [ U_corr^(l) · U_local^(l) · (⊗_{j=1}^{10} R_z(β·x_{10(l-1)+j}) R_x(α·x_{10(l-1)+j}) ) ])
                · U_perm
                · (∏_{l=5}^{8} [ U_corr^(l) · U_local^(l) · (⊗_{j=1}^{10} R_z(β·x_{10(l-1)+j}) R_x(α·x_{10(l-1)+j}) ) ]) |0>^(⊗10)
    
    Note:
      - The circuit is intended to run on 10 qubits. The input vector x must therefore have 80 components.
      - The global entanglement block applies CZ gates on pairs defined by a precomputed correlation matrix. If no such
        matrix is provided, it defaults to applying CZ gates on all pairs (i, j) with i < j.
    """
    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, layers: int = 8,
                 corr_pairs: Optional[List[Tuple[int, int]]] = None) -> None:
        """Initialize the Sparse Permutation Cyclic Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input segmented into 8 layers, n_qubits should be 10.
            alpha (float): Scaling factor for RX rotations.
            beta (float): Scaling factor for RZ rotations.
            layers (int): Number of layers; default is 8.
            corr_pairs (Optional[List[Tuple[int, int]]]): Precomputed qubit pairs for the global entanglement block.
                If None, defaults to all pairs (i, j) with i < j.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.layers: int = layers

        if corr_pairs is None:
            # Default global entanglement: apply CZ between every distinct pair (i < j)
            self.corr_pairs: List[Tuple[int, int]] = [
                (i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)
            ]
        else:
            self.corr_pairs = corr_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sparse Permutation Cyclic Map.

        The 80-dimensional input x is divided into 8 layers of 10 features each. For each layer l (0 ≤ l < 8), the following
        operations are executed on the current mapping of the qubits:
          1. Data encoding: For each qubit j (0 ≤ j < n_qubits), apply RZ and RX rotations with angles beta * x[10*l + j]
             and alpha * x[10*l + j], respectively.
          2. Local entanglement block: Apply a cyclic ring of CZ gates connecting adjacent qubits in the current mapping.
          3. Global entanglement block: Apply CZ gates between qubit pairs specified by the precomputed correlation matrix,
             using the current mapping.
          4. A deterministic permutation block is applied exactly once after layer 4 (i.e. after l == 3) to reassign the
             qubit ordering before processing the remaining layers.

        Args:
            x (np.ndarray): 1D input array with 80 elements (n_qubits * layers).
        """
        required_features = self.n_qubits * self.layers
        if x.shape[0] != required_features:
            raise ValueError(f"Input data must have {required_features} features, but got {x.shape[0]}")

        # Initialize the mapping from logical qubits to physical qubits
        current_mapping = list(range(self.n_qubits))

        # Process each layer
        for layer in range(self.layers):
            # Data encoding: for each qubit, encode the feature with a RZ rotation followed by a RX rotation
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                # Apply RZ rotation with angle beta * feature
                qml.RZ(phi=self.beta * x[feature_index], wires=current_mapping[qubit])
                # Apply RX rotation with angle alpha * feature
                qml.RX(phi=self.alpha * x[feature_index], wires=current_mapping[qubit])

            # Local entanglement block: apply a cyclic ring of CZ gates
            for j in range(self.n_qubits):
                qml.CZ(wires=[current_mapping[j], current_mapping[(j + 1) % self.n_qubits]])

            # Global entanglement block: apply CZ gates based on the precomputed correlation pairs
            for pair in self.corr_pairs:
                qml.CZ(wires=[current_mapping[pair[0]], current_mapping[pair[1]]])

            # Apply a single deterministic permutation block between layer 4 and layer 5
            # Since layers are 0-indexed, after finishing layer index 3 (i.e., the 4th layer) we update the mapping
            if layer == 3:
                # Fixed permutation: perform a cyclic shift of the qubit indices
                current_mapping = current_mapping[1:] + current_mapping[:1]