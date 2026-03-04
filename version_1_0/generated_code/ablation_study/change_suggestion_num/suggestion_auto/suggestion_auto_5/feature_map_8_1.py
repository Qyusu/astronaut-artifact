import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class SimplifiedFixedCrossGroupRYFeatureMap(BaseFeatureMap):
    """
    Simplified Fixed Cross-Group RY Feature Map.

    This feature map partitions the 80 PCA-derived features into 8 blocks of 10 features each.
    For each block:
      - Every qubit undergoes an RY rotation with an angle equal to π times the corresponding normalized feature value.
      - A cyclic entanglement stage is applied by connecting consecutive qubits with CZ gates (with wrap-around).
      - A fixed cross-group entanglement stage is applied using a predetermined pairing set S = {(1,6), (2,7), (3,8), (4,9), (5,10)}
        (converted to 0-indexed wires: {(0,5), (1,6), (2,7), (3,8), (4,9)}).

    The overall unitary is given by:
      U(x) = ∏_{l=0}^{7} [ (⊗_{i=1}^{10} RY(π * x_{10l+i})) ⋅ (∏_{i=1}^{10} CZ(i, i+1)) ⋅ (∏_{(j,k) ∈ S} CZ(j,k)) ]

    Note:
      - The features ordering may be optimized offline based on PCA correlation data.
      - The circuit is executed on a 10-qubit simulator, and the 80 features are mapped sequentially.

    Args:
        n_qubits (int): Number of qubits in the circuit (expected to be 10).
        reps (int, optional): Number of blocks. Defaults to 8 (for 80 features in total).
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Simplified Fixed Cross-Group RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            reps (int, optional): Number of feature blocks. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Expected to be 80 features

        # Define the fixed cross-group pairing set S (converted from 1-indexed to 0-indexed):
        # Original S = {(1,6), (2,7), (3,8), (4,9), (5,10)} becomes {(0,5), (1,6), (2,7), (3,8), (4,9)}
        self.cross_group_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Fixed Cross-Group RY Feature Map.

        The input 80-dimensional vector is partitioned into 8 blocks of 10 features each.
        For each block:
          1. Apply RY rotations on each qubit with angle π * feature_value.
          2. Apply a cyclic entanglement stage with CZ gates between consecutive qubits (with wrap-around).
          3. Apply a fixed cross‐group entanglement stage using the predetermined pairing set.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Iterate over each block of features
        for block in range(self.reps):
            start_idx = block * self.n_qubits
            end_idx = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]

            # 1. Apply RY rotations on each qubit in the block
            for wire in range(self.n_qubits):
                angle = np.pi * float(block_features[wire])
                qml.RY(phi=angle, wires=[wire])

            # 2. Cyclic entanglement: apply CZ gates between consecutive qubits (with wrap-around)
            for wire in range(self.n_qubits):
                next_wire = (wire + 1) % self.n_qubits
                qml.CZ(wires=[wire, next_wire])

            # 3. Fixed cross-group entanglement stage using predefined pairs
            for (wire1, wire2) in self.cross_group_pairs:
                qml.CZ(wires=[wire1, wire2])
