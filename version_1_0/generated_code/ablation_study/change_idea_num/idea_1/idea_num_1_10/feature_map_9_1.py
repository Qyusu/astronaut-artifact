import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class ImportanceTailoredHybridInterleavedMap(BaseFeatureMap):
    """
    Importance-Tailored Hybrid Interleaved Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input (sorted by descending eigenvalue magnitudes)
    into a quantum state. The 80 features are uniformly distributed among the qubits, so that each qubit receives 8
    features, which are partitioned into 8 sequential blocks.

    For each block b, a fixed rotation gate is applied with an angle of π times the normalized feature value.
    The most informative block (block 1) uses a R_z rotation to maximize sensitivity, while for b ≥ 2 the rotation
    axes follow a cyclic pattern (e.g. R_x, R_y, R_z, R_x, ...).

    Immediately following each of the first 7 blocks, a hybrid entanglement layer is applied. This layer is a
    composition of a nearest-neighbor CZ ring and a selective fully-connected CZ layer. The selective fully-
    connected layer activates CZ gates only between qubit pairs having PCA covariance values, for the given block,
    that exceed an adaptive threshold. The adaptive threshold is provided as a hyperparameter and can be refined
    using hardware error calibration data.

    Finally, a global fully-connected entanglement layer is applied across all qubits to integrate local and
    global correlations.

    Overall, the circuit is defined as:
        |Φ(x)⟩ = U_global · [∏_(b=1)^(7) (E_hyb^(b) · U_rot^(b))] · U_rot^(8) |0⟩^(⊗n)
    where for each block b,
        U_rot^(b) = ⨂_(q=1)^n R_{α(b)}(π · x_(q,b))
    with α(1)=R_z and for b ≥ 2 the axes cycle (e.g., R_x, R_y, R_z, ...).

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        adaptive_threshold (float): Threshold for activating selective CZ gates in the hybrid entanglement layers. Default is 0.5.
        covariance_matrices (list[np.ndarray]): A list of 7 covariance matrices (one for each block 1 to 7), each of shape (n_qubits, n_qubits),
                                                encoding PCA covariance information. Only CZ gates corresponding to pairs with a covariance
                                                value exceeding the adaptive_threshold will be applied. If not provided, defaults to matrices of ones.
    """

    def __init__(self, n_qubits: int = 10, adaptive_threshold: float = 0.5, covariance_matrices: list = None) -> None:
        """
        Initialize the Importance-Tailored Hybrid Interleaved Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            adaptive_threshold (float, optional): Adaptive threshold for selective entanglement. Default is 0.5.
            covariance_matrices (list of np.ndarray, optional): List of 7 covariance matrices for blocks 1 to 7.
                Each matrix should be of shape (n_qubits, n_qubits). If None, defaults to matrices of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.adaptive_threshold = adaptive_threshold
        if covariance_matrices is None:
            # Default: all ones so that every connection is activated
            self.covariance_matrices = [np.ones((n_qubits, n_qubits)) for _ in range(7)]
        else:
            if len(covariance_matrices) != 7:
                raise ValueError("covariance_matrices must be a list of 7 matrices, one for each block 1 to 7")
            self.covariance_matrices = covariance_matrices

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Importance-Tailored Hybrid Interleaved Map feature map.

        The 80-dimensional input vector is divided evenly among the qubits (8 features per qubit).
        For each qubit q with features x_{q,1}, …, x_{q,8}, the encoding is performed in 8 blocks as follows:
          - For block 1, apply R_z(π * x_{q,1}).
          - For blocks b = 2,...,8, apply a rotation with axis chosen cyclically from (R_x, R_y, R_z);
            here we choose: block 2: R_x, block 3: R_y, block 4: R_z, block 5: R_x, block 6: R_y, block 7: R_z, block 8: R_x.

        After each of the first 7 blocks, a hybrid entanglement layer is applied, which consists of:
          1. A nearest-neighbor CZ ring (to capture local correlations).
          2. A selective fully-connected CZ layer that applies a CZ gate between qubits i and j if the corresponding
             entry in the covariance matrix for that block exceeds the adaptive threshold.

        Finally, a global fully-connected entanglement layer is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For a 10-qubit system, expected shape is (80,).
        """
        total_features = len(x)
        expected_features = self.n_qubits * 8
        if total_features != expected_features:
            raise ValueError(f"Input feature vector length {total_features} does not match the expected length {expected_features} (n_qubits * 8).")

        features_per_qubit = 8
        
        # Define rotation gates for blocks 1 to 8.
        # Block 1 uses R_z for maximum sensitivity.
        # For blocks 2 to 8, we follow a cyclic pattern: R_x, R_y, R_z, R_x, R_y, R_z, R_x.
        rotation_gates = [qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX]
        
        # Define helper function: Nearest-neighbor entanglement (CZ ring).
        def nearest_neighbor_entanglement():
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
        
        # Define helper function: Selective fully-connected entanglement for a given block.
        def selective_fc_entanglement(block_idx: int):
            # block_idx is 1-indexed (1 to 7 for the first 7 blocks)
            cov_matrix = self.covariance_matrices[block_idx - 1]
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    if cov_matrix[i, j] > self.adaptive_threshold:
                        qml.CZ(wires=[i, j])
        
        # Define hybrid entanglement layer for a given block (blocks 1 to 7)
        def hybrid_entanglement(block_idx: int):
            nearest_neighbor_entanglement()
            selective_fc_entanglement(block_idx)
        
        # Process blocks 1 to 7 with interleaved hybrid entanglement layers.
        for block in range(1, 8):  # block indices 1..7
            # Apply rotation for block 'block'
            for qubit in range(self.n_qubits):
                feature_index = qubit * features_per_qubit + (block - 1)
                angle = np.pi * x[feature_index]
                rotation_gates[block - 1](phi=angle, wires=[qubit])
            # Apply the hybrid entanglement layer for this block
            hybrid_entanglement(block)
        
        # Process block 8 (final rotation block without a following entanglement layer)
        block = 8
        for qubit in range(self.n_qubits):
            feature_index = qubit * features_per_qubit + (block - 1)
            angle = np.pi * x[feature_index]
            rotation_gates[block - 1](phi=angle, wires=[qubit])
        
        # Apply final global fully-connected entanglement layer.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
