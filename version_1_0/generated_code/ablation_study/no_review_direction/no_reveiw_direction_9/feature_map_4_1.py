import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Enhanced Statistical Overlap Encoder with Simplified Connectivity.

    This feature map encodes an 80-dimensional normalized input using a dual strategy. For each qubit,
    an optimized overlapping feature block is assigned (determined offline via statistical metrics such as
    correlation, variance, and mutual information). For every feature in the block, sequential R_y and R_z
    rotations are applied with angles scaled by fixed linear factors (beta and alpha respectively).
    Following the local rotations, a cyclic ring entanglement layer is applied, connecting each qubit
    to its neighbor in a ring configuration. An adaptive connectivity layer then entangles non-neighboring
    qubits if their optimized feature groups have a statistically significant overlap.

    The overall circuit for L layers is given by:
      |Φ(x)⟩ = ∏ₗ [ U_overlap^{(l)} U_ring^{(l)} ⊗_{i=1}^{n_qubits} ∏_{j∈G^{stat}_i} (R_y(βx_j) R_z(αx_j)) ] |0⟩^(⊗ n_qubits)
    where G^{stat}_i represents the optimized normalized feature set for qubit i.
    """

    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 1,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 optimized_groups: list = None,
                 group_size: int = 12,
                 overlap: int = 4,
                 overlap_threshold: int = 3
                 ) -> None:
        """
        Initialize the Enhanced Statistical Overlap Encoder with Simplified Connectivity.

        Args:
            n_qubits (int): Number of qubits. (Typically 10 for the 80-dimensional input.)
            n_layers (int): Number of repeated layers in the circuit. Default is 1.
            alpha (float): Scaling factor for R_z rotations. Default is 1.0.
            beta (float): Scaling factor for R_y rotations. Default is 1.0.
            optimized_groups (list): Optional list of lists with feature indices for each qubit.
                                     If None, default groups are generated based on group_size and overlap.
            group_size (int): The number of features per qubit in default grouping. Default is 12.
            overlap (int): The number of overlapping features between adjacent default groups. Default is 4.
            overlap_threshold (int): Minimum number of common features between qubits to trigger adaptive entanglement.
                                     Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.overlap_threshold: int = overlap_threshold

        # Generate default optimized groups if not provided
        if optimized_groups is None:
            groups = []
            step: int = group_size - overlap  # effective step between groups
            for i in range(n_qubits):
                start: int = i * step
                end: int = start + group_size
                if end > 80:
                    end = 80
                groups.append(list(range(start, end)))
            self.optimized_groups = groups
        else:
            self.optimized_groups = optimized_groups

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Enhanced Statistical Overlap Encoder with Simplified Connectivity.

        For each layer, the procedure is as follows:
          1. Local Encoding:
             For each qubit i, iterate over its assigned optimized feature group G^{stat}_i. For each feature index j in
             the group, apply an R_y rotation with angle β * x[j] followed by an R_z rotation with angle α * x[j].
          2. Cyclic Ring Entanglement:
             Connect qubits in a ring using CNOT gates. Specifically, connect qubit i to i+1 for i=0,...,n_qubits-2 and
             connect the last qubit back to the first.
          3. Adaptive Connectivity:
             For each pair of non-adjacent qubits (i, j), if the overlap between their optimized feature groups is at least
             overlap_threshold, apply a CNOT gate to further entangle them.

        Args:
            x (np.ndarray): Input data sample with shape (80,), with values normalized to [0, 1].
        """
        for layer in range(self.n_layers):
            # Step 1: Local Encoding
            for i in range(self.n_qubits):
                group = self.optimized_groups[i]
                for feature in group:
                    # Apply R_y rotation with angle scaled by beta * x[feature]
                    qml.RY(phi=self.beta * float(x[feature]), wires=i)
                    # Apply R_z rotation with angle scaled by alpha * x[feature]
                    qml.RZ(phi=self.alpha * float(x[feature]), wires=i)

            # Step 2: Cyclic Ring Entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            # Complete the ring by connecting the last qubit to the first
            qml.CNOT(wires=[self.n_qubits - 1, 0])

            # Step 3: Adaptive Connectivity
            # Entangle non-adjacent qubits with statistically significant group overlap
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    # Skip qubits already connected in the cyclic ring
                    if j == i + 1 or (i == 0 and j == self.n_qubits - 1):
                        continue
                    set_i = set(self.optimized_groups[i])
                    set_j = set(self.optimized_groups[j])
                    overlap_count = len(set_i.intersection(set_j))
                    if overlap_count >= self.overlap_threshold:
                        qml.CNOT(wires=[i, j])
