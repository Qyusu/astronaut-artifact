import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """Permutation Enhanced Comprehensive Correlation Re-uploading Map feature map.

    This feature map implements the following steps for an input 80-dimensional PCA-reduced MNIST data vector:
      1. The 80 features are partitioned into 10 groups of 8 features (or more generally, 8 features per qubit), such that for each layer l (0 ≤ l < 8)
         and each qubit j (0 ≤ j < n_qubits), the feature x[8*j + l] is used.
      2. Data encoding: Each qubit j is rotated by R_y and R_x gates with angles given by delta * x[8*j + l] and gamma * x[8*j + l], respectively.
      3. Permutation block (U_perm): A dynamic qubit permutation is applied by performing a cyclic permutation using qml.SWAP gates.
         The permutation offset is set to (layer+1), ensuring that the qubit ordering is altered differently across layers.
      4. Local entanglement block (U_local): A ring of CNOT gates connects each qubit to its neighbor in a cyclic fashion.
      5. Comprehensive correlation entanglement block (U_corr): CZ gates are applied between qubits based on a precomputed set of correlated pairs.
         By default, if no correlation pairs are provided, the map applies CZ gates on all pairs (i, j) with j - i >= 2 to avoid redundancy with the local block.
      6. Optional error mitigation block (U_err): A fixed error correction protocol is applied by executing two consecutive PauliX gates per qubit,
         serving as a placeholder for symmetry-based error detection techniques.

    The overall circuit for an input state |0>^(⊗n_qubits) is given by:
      |Φ(x)> = ∏_(l=0)^(7) [ U_err^(l) · U_corr^(l) · U_local^(l) · U_perm^(l) ( ⨂_(j=0)^(n_qubits-1) R_y(δ·x[8*j+l]) R_x(γ·x[8*j+l]) ) ] |0>^(⊗n_qubits)

    Note: Although the design is conceptually independent of the qubit number, the provided input dimension (80) requires that n_qubits * 8 = 80.
    For execution on a 10-qubit simulator, n_qubits should be set to 10.
    """

    def __init__(self, n_qubits: int, gamma: float = 1.0, delta: float = 1.0, layers: int = 8,
                 corr_pairs: List[Tuple[int, int]] = None, use_err: bool = True) -> None:
        """Initialize the Permutation Enhanced Comprehensive Correlation Re-uploading Map.

        Args:
            n_qubits (int): Number of qubits. (For an 80-dimensional input, n_qubits * 8 must equal 80.)
            gamma (float): Scaling factor for RX rotations; default is 1.0.
            delta (float): Scaling factor for RY rotations; default is 1.0.
            layers (int): Number of layers (expected to be 8 to match 8 features per qubit); default is 8.
            corr_pairs (List[Tuple[int, int]]): Precomputed qubit pairs for the comprehensive correlation entanglement block.
                If None, a default set is used: all pairs (i, j) with j - i >= 2.
            use_err (bool): Flag to enable the optional error mitigation block; default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma  # Scaling factor for RX rotations
        self.delta: float = delta  # Scaling factor for RY rotations
        self.layers: int = layers
        self.use_err: bool = use_err

        # Define default comprehensive correlation pairs if none are provided
        if corr_pairs is None:
            self.corr_pairs: List[Tuple[int, int]] = [
                (i, j) for i in range(n_qubits) for j in range(i + 2, n_qubits)
            ]
        else:
            self.corr_pairs = corr_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation Enhanced Comprehensive Correlation Re-uploading Map.

        The circuit is constructed over a number of layers. In each layer l (0-indexed), the following steps are applied:
          1. For each qubit j, encode the feature x[8*j + l] using RY (with angle delta * x) and RX (with angle gamma * x).
          2. Apply a dynamic permutation block that cyclically rearranges the qubit ordering.
          3. Apply a local entanglement block using a cyclic ring of CNOT gates.
          4. Apply a comprehensive correlation entanglement block using CZ gates on precomputed qubit pairs.
          5. Optionally, apply an error mitigation block that executes a fixed error correction protocol.

        Args:
            x (np.ndarray): Input feature vector of dimension (8 * n_qubits, ).
        """
        required_features = 8 * self.n_qubits
        if x.shape[0] != required_features:
            raise ValueError(f"Input data must be of dimension {required_features} (got {x.shape[0]}).")

        for layer in range(self.layers):
            # Data encoding: Apply RY and RX rotations on each qubit using the corresponding feature
            for qubit in range(self.n_qubits):
                feature_index = (8 * qubit) + layer
                qml.RY(phi=self.delta * x[feature_index], wires=[qubit])
                qml.RX(phi=self.gamma * x[feature_index], wires=[qubit])

            # Permutation block: Cyclically permute the qubits with an offset dependent on the layer
            # Here, offset is defined as (layer + 1). A cyclic permutation by one is achieved by sequential SWAP operations.
            offset: int = layer + 1
            for _ in range(offset):
                # Perform a cyclic swap chain: swap qubit 0 with 1, then 1 with 2, ..., up to n_qubits-2 with n_qubits-1
                for j in range(self.n_qubits - 1):
                    qml.SWAP(wires=[j, j + 1])

            # Local entanglement block: Apply CNOT gates in a cyclic ring connecting adjacent qubits
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # Comprehensive correlation entanglement block: Apply CZ gates for each precomputed correlated qubit pair
            for pair in self.corr_pairs:
                qml.CZ(wires=[pair[0], pair[1]])

            # Optional error mitigation block: Apply a fixed error correction protocol using two consecutive PauliX gates per qubit
            if self.use_err:
                for qubit in range(self.n_qubits):
                    qml.PauliX(wires=[qubit])
                    qml.PauliX(wires=[qubit])
