import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# This feature map implements the Hierarchical Multi-Scale Overlap Feature Map.
# It combines a global linear encoding with a local encoding over optimized overlapping groups.
# For each qubit, a global rotation angle is computed as the inner product between the full 80-dimensional input
# and a fixed weight vector, while a local rotation angle is computed from a scaled sum of input features
# in an optimized local group. The qubit is then rotated with an R_y gate (local encoding) followed by an R_z gate
# (global encoding). Afterwards, a ladder (chain) entanglement layer is applied, followed by an extended connectivity
# layer (with noise mitigation via a calibration R_z rotation) to capture both local and long-range correlations.


class SeedFeatureMap(BaseFeatureMap):
    """
    Hierarchical Multi-Scale Overlap Feature Map.

    This feature map implements a hierarchical quantum encoding strategy that combines a global linear encoding
    with a local encoding over optimized overlapping feature groups. Specifically, for each qubit i:
      - A global rotation angle is computed as the inner product phi^(g)_i = sum_{j=1}^{80} W_{ij} x_j, where W
        is a fixed weight matrix.
      - A local rotation angle is computed as phi^(l)_i = gamma * sum_{j in G_i^(opt)} x_j, where G_i^(opt) denotes
        the optimized overlapping group for qubit i.
    Each qubit is then sequentially rotated with an R_y gate (encoding local information) followed by an R_z gate
    (encoding global contribution).
    Finally, a ladder entanglement layer (using CNOT gates between neighboring qubits) and an extended connectivity
    layer (using additional CNOT gates with calibration corrections for noise mitigation) are applied.

    The overall circuit is given by:
      |Φ(x)⟩ = U_ext [⊗_{i=1}^{n_qubits} R_z(phi^(g)_i) R_y(phi^(l)_i)] |0⟩^(⊗ n_qubits),
    where U_ext = U_chain U_connect combines the ladder and extended connectivity operations.
    """

    def __init__(self, n_qubits: int, gamma: float = 1.0, W: np.ndarray = None,
                 optimized_groups: list = None, ext_pairs: list = None, ext_calib: float = 0.05) -> None:
        """
        Initialize the Hierarchical Multi-Scale Overlap Feature Map.

        Args:
            n_qubits (int): Number of qubits. Expected to be 10 for 80-dimensional input data.
            gamma (float): Scaling factor for local encoding rotation angles. Default is 1.0.
            W (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for global encoding. If None, defaults to a uniform matrix.
            optimized_groups (list): List of lists defining optimized overlapping feature indices for each qubit.
                                     If None, a default overlapping group is created with group size 10 and an overlap of 2 features.
            ext_pairs (list): List of tuples defining qubit pairs for extended connectivity. If None, defaults to pairs (i, i+2).
            ext_calib (float): Calibration angle (in radians) for noise mitigation in extended connectivity. Default is 0.05.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.ext_calib: float = ext_calib

        # Initialize the fixed weight matrix W. Shape: (n_qubits, 80).
        if W is None:
            # Default: uniform weight matrix that averages over the 80 features
            self.W: np.ndarray = np.ones((n_qubits, 80)) / 80.0
        else:
            self.W: np.ndarray = W

        # Create default optimized groups if none are provided.
        if optimized_groups is None:
            groups = []
            group_size = 10  # Local group size
            overlap = 2      # Overlap between consecutive groups
            step = group_size - overlap
            for i in range(n_qubits):
                start = i * step
                end = min(start + group_size, 80)
                groups.append(list(range(start, end)))
            self.optimized_groups = groups
        else:
            self.optimized_groups = optimized_groups

        # Create default extended connectivity pairs if none are provided.
        if ext_pairs is None:
            pairs = []
            for i in range(self.n_qubits - 2):
                pairs.append((i, i + 2))
            self.ext_pairs = pairs
        else:
            self.ext_pairs = ext_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hierarchical Multi-Scale Overlap Feature Map.

        Encoding steps:
          1. For each qubit i, compute the global rotation angle phi^(g)_i as the inner product of the weight vector W[i] and x.
          2. For each qubit i, compute the local rotation angle phi^(l)_i as gamma times the sum of x[j] for j in the optimized group.
          3. Apply an R_y gate (local encoding) followed by an R_z gate (global encoding) on each qubit.
          4. Apply a ladder entanglement layer by connecting sequential qubits using CNOT gates.
          5. Apply an extended connectivity layer using CNOT gates between selected qubit pairs, with a calibration R_z rotation
             on the target qubit for noise mitigation.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Step 1 & 2: Local and global encoding for each qubit
        for i in range(self.n_qubits):
            # Global encoding: Compute the inner product between W[i] and x
            phi_global: float = float(np.dot(self.W[i], x))
            
            # Local encoding: Compute the scaled sum of features within the optimized group
            group = self.optimized_groups[i]
            phi_local: float = self.gamma * float(np.sum(x[group]))
            
            # Apply the local rotation with R_y (local information encoded first)
            qml.RY(phi=phi_local, wires=i)
            # Follow with the global rotation using R_z (global contribution encoded second)
            qml.RZ(phi=phi_global, wires=i)
        
        # Step 3: Ladder entanglement layer (chain entanglement between neighbors)
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        
        # Step 4: Extended connectivity layer with noise mitigation calibration
        for pair in self.ext_pairs:
            control, target = pair
            if control < self.n_qubits and target < self.n_qubits:
                qml.CNOT(wires=[control, target])
                # Apply a calibration R_z rotation on the target qubit to mitigate noise
                qml.RZ(phi=self.ext_calib, wires=target)
