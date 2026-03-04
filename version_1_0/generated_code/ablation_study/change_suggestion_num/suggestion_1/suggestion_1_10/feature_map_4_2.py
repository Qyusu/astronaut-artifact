import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Permutation-Integrated Dual-Block Cyclic Map with Fixed Reordering feature map.

    This feature map implements a dual-block cyclic structure by processing an 80-dimensional PCA-reduced data vector.
    The circuit is constructed in 8 sequential layers. In each layer l (l = 0,...,7), the following operations are performed:
      1. Data encoding: The layer uses 10 features to perform fixed rotations on 10 qubits. For qubit j (0 ≤ j < 10), 
         the rotations are given by:
             Rz(β * x[10*l + j]) followed by Rx(α * x[10*l + j])
         where α and β are scaling factors.
      2. Permutation block (U_perm): A deterministic cyclic permutation is applied by executing a SWAP gate between each qubit j 
         and qubit (j+1 mod 10). This fixed reordering allows different combinations of features to interact.
      3. Local entanglement block (U_local): A cyclic ring of CZ gates is applied, where each qubit is entangled with its neighbor
         in a cyclic fashion.
      4. Comprehensive correlation block (U_corr): Additional CZ gates are applied according to a precomputed set of qubit pairs.
         By default, if no specific pairs are provided, an automatic selection is used that entangles all non-neighboring qubits
         (excluding pairs that are already connected by the local block).
      5. Optional error mitigation block (U_err): A fixed error mitigation protocol is applied using two consecutive PauliX gates
         per qubit, serving as a placeholder for bit flip tolerance operations.

    The overall circuit is given by:
      |Φ(x)> = ∏_(l=0)^(7) [ U_err^(l) · U_corr^(l) · U_local^(l) · U_perm^(l) · ( ⨂_(j=0)^(9) Rz(β * x[10*l+j]) Rx(α * x[10*l+j]) ) ] |0>^(⊗10)

    Note: The input data x must be an 80-dimensional vector (i.e., layers * n_qubits) and the design is intended to be executed
    on a 10-qubit simulator (n_qubits = 10).
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, layers: int = 8,
                 corr_pairs: Optional[List[Tuple[int, int]]] = None, use_err: bool = True) -> None:
        """Initialize the Permutation-Integrated Dual-Block Cyclic Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits * 8 must equal 80 (e.g., 10 qubits).
            alpha (float): Scaling factor for the Rx rotations; default is 1.0.
            beta (float): Scaling factor for the Rz rotations; default is 1.0.
            layers (int): Number of layers in the circuit; default is 8.
            corr_pairs (Optional[List[Tuple[int, int]]]): List of qubit pairs for the comprehensive correlation entanglement block.
                If None, a default set is used that applies CZ gates to all non-neighboring qubits (with cyclic neighbor pairs
                excluded).
            use_err (bool): Whether to include the error mitigation block; default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.layers: int = layers
        self.use_err: bool = use_err

        # Set up default correlation pairs if not provided: select all non-neighboring qubit pairs in a cyclic ring
        if corr_pairs is None:
            self.corr_pairs: List[Tuple[int, int]] = []
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    # Exclude immediate neighbors in a cyclic arrangement
                    if (j == i + 1) or (i == 0 and j == n_qubits - 1):
                        continue
                    self.corr_pairs.append((i, j))
        else:
            self.corr_pairs = corr_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation-Integrated Dual-Block Cyclic Map with Fixed Reordering.

        For each layer l (0 ≤ l < layers):
          1. Data encoding: For each qubit j (0 ≤ j < n_qubits), apply Rz and Rx rotations using the feature x[10*l + j].
          2. Permutation block (U_perm): Apply a fixed cyclic permutation via SWAP gates among the qubits.
          3. Local entanglement block (U_local): Apply CZ gates in a cyclic ring to entangle adjacent qubits.
          4. Comprehensive correlation block (U_corr): Apply CZ gates on predetermined qubit pairs.
          5. Optional error mitigation block (U_err): Apply two consecutive PauliX gates on each qubit.

        Args:
            x (np.ndarray): Input feature vector. Expected dimension is layers * n_qubits (80 for 10 qubits and 8 layers).
        """
        required_features = self.layers * self.n_qubits
        if x.shape[0] != required_features:
            raise ValueError(f"Input data must be of dimension {required_features}, got {x.shape[0]}")

        for layer in range(self.layers):
            # Data encoding: Apply Rz and Rx rotations for current layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                qml.RZ(phi=self.beta * x[feature_index], wires=[qubit])
                qml.RX(phi=self.alpha * x[feature_index], wires=[qubit])

            # Permutation block: Fixed cyclic permutation via SWAP gates
            for j in range(self.n_qubits):
                qml.SWAP(wires=[j, (j + 1) % self.n_qubits])

            # Local entanglement block: Apply CZ gates in a cyclic ring (neighbors entanglement)
            for j in range(self.n_qubits):
                qml.CZ(wires=[j, (j + 1) % self.n_qubits])

            # Comprehensive correlation block: Apply CZ gates for all predetermined qubit pairs
            for pair in self.corr_pairs:
                qml.CZ(wires=[pair[0], pair[1]])

            # Optional error mitigation block: Apply two consecutive PauliX gates per qubit
            if self.use_err:
                for qubit in range(self.n_qubits):
                    qml.PauliX(wires=[qubit])
                    qml.PauliX(wires=[qubit])
