import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Overlapping Reuploading with Inter-Group Fusion Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into eight fixed groups
    of 10 features each. For each group, sequential R_Z and R_X rotations are applied with angles computed as
    π multiplied by the feature value and a fixed, PCA-derived scaling factor. Intra-group entanglement is
    induced by a circular chain of CNOT gates. In addition, two sparse global entanglement stages (using
    predetermined CNOT pairings) are applied to capture long-range correlations. Uniquely, overlapping
    reuploading layers are inserted at the boundaries between groups to fuse adjacent group features via a
    fixed linear combination with predetermined weights. This overlap operation applies additional R_Z and
    R_X rotations based on a weighted sum of the boundary features, thereby reinforcing inter-group
    interactions.

    The circuit is organized in three segments:
      1. Local encoding of groups:
         - Groups 1 to 3 (indices 0,1,2),
         - Groups 4 to 6 (indices 3,4,5), and
         - Groups 7 and 8 (indices 6,7).
      2. Sparse global entanglement stages (using fixed CNOT pairings), applied after groups 3 and 6.
      3. Overlapping reuploading layers that fuse the boundary features between groups 3 & 4 and between groups 6 & 7.

    Note: Although the design is independent of the number of qubits, it will be executed on a 10-qubit simulator,
    meaning that all operations act on wires 0 through 9.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: Optional[List[float]] = None,          # List of 8 scaling factors for groups 1-8
        sparse_global_pairs_1: Optional[List[Tuple[int, int]]] = None,  # Sparse entanglement pairs for stage 1
        sparse_global_pairs_2: Optional[List[Tuple[int, int]]] = None,  # Sparse entanglement pairs for stage 2
        overlap_scaling: Optional[List[float]] = None,         # Overlap scaling factors for the 2 overlapping layers
        overlap_weight: Optional[List[float]] = None           # Overlap weights (w) for the 2 overlapping layers
    ) -> None:
        """
        Initialize the Overlapping Reuploading with Inter-Group Fusion Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            local_scaling (Optional[List[float]]): List of 8 fixed PCA-derived scaling factors for the local encoding of each group.
                Defaults to ones if not provided.
            sparse_global_pairs_1 (Optional[List[Tuple[int, int]]]): Qubit pairs for the first sparse global entanglement stage.
                Defaults to [(0, 5), (1, 6)] if not provided.
            sparse_global_pairs_2 (Optional[List[Tuple[int, int]]]): Qubit pairs for the second sparse global entanglement stage.
                Defaults to [(2, 7), (3, 8)] if not provided.
            overlap_scaling (Optional[List[float]]): List of 2 fixed scaling factors (o) for the overlapping reuploading layers.
                Defaults to [1.0, 1.0] if not provided.
            overlap_weight (Optional[List[float]]): List of 2 weights (w) for forming the linear combination at the overlap.
                Each weight should satisfy 0 < w < 1. Defaults to [0.5, 0.5] if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # There are 8 groups for local encoding
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Define default sparse global entanglement pairings for two stages
        if sparse_global_pairs_1 is None:
            self.sparse_global_pairs_1 = [(0, 5), (1, 6)]
        else:
            self.sparse_global_pairs_1 = sparse_global_pairs_1

        if sparse_global_pairs_2 is None:
            self.sparse_global_pairs_2 = [(2, 7), (3, 8)]
        else:
            self.sparse_global_pairs_2 = sparse_global_pairs_2

        # Overlapping reuploading parameters for two boundaries
        if overlap_scaling is None:
            self.overlap_scaling = [1.0, 1.0]
        else:
            if len(overlap_scaling) != 2:
                raise ValueError("overlap_scaling must be a list of 2 floats.")
            self.overlap_scaling = overlap_scaling

        if overlap_weight is None:
            self.overlap_weight = [0.5, 0.5]
        else:
            if len(overlap_weight) != 2:
                raise ValueError("overlap_weight must be a list of 2 floats.")
            self.overlap_weight = overlap_weight

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map circuit using the Overlapping Reuploading with Inter-Group Fusion design.

        The 80-dimensional input is divided into eight groups (each with 10 features). The circuit operates as follows:
          1. Apply local encoding (R_Z and R_X rotations) with intra-group entanglement for groups 1-3.
          2. Apply the first sparse global entanglement stage using fixed CNOT pairings.
          3. Apply an overlapping reuploading layer fusing the boundary between group 3 and group 4.
          4. Apply local encoding for groups 4-6.
          5. Apply the second sparse global entanglement stage using fixed CNOT pairings.
          6. Apply an overlapping reuploading layer fusing the boundary between group 6 and group 7.
          7. Apply local encoding for groups 7 and 8.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Local encoding for groups 1 to 3 (groups 0, 1, 2 in 0-indexing)
        for group in range(0, 3):
            self._apply_local_block(group=group, x=x)

        # First sparse global entanglement stage
        self._apply_sparse_global_stage(sparse_pairs=self.sparse_global_pairs_1)

        # Apply overlapping reuploading layer between group 3 and group 4 (i.e., groups with indices 2 and 3)
        self._apply_overlap_block(g1=2, g2=3, stage=1, x=x)

        # Local encoding for groups 4 to 6 (groups 3, 4, 5)
        for group in range(3, 6):
            self._apply_local_block(group=group, x=x)

        # Second sparse global entanglement stage
        self._apply_sparse_global_stage(sparse_pairs=self.sparse_global_pairs_2)

        # Apply overlapping reuploading layer between group 6 and group 7 (i.e., groups with indices 5 and 6)
        self._apply_overlap_block(g1=5, g2=6, stage=2, x=x)

        # Local encoding for groups 7 and 8 (groups 6 and 7)
        for group in range(6, 8):
            self._apply_local_block(group=group, x=x)

    def _apply_local_block(self, *, group: int, x: np.ndarray) -> None:
        """
        Apply the local encoding for a given group.

        For group g, the 10 features from x are encoded on all qubits via R_Z and R_X rotations using the angle:
          angle = π * s_g * x[10*g + j]
        where s_g is the scaling factor for group g, and j indexes the qubits (0 to n_qubits-1).
        Intra-group entanglement is then induced via a circular chain of CNOT gates.

        Args:
            group (int): Group index (0 to 7 corresponding to groups 1 to 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        start_idx = group * 10
        for qubit in range(self.n_qubits):
            angle = np.pi * self.local_scaling[group] * x[start_idx + qubit]
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])

        # Introduce intra-group entanglement with a circular chain of CNOT gates
        self._apply_intra_group_entanglement()

    def _apply_intra_group_entanglement(self) -> None:
        """
        Apply a circular chain of CNOT gates across all qubits to induce local entanglement.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_sparse_global_stage(self, *, sparse_pairs: List[Tuple[int, int]]) -> None:
        """
        Apply a sparse global entanglement stage using fixed CNOT pairings.

        Args:
            sparse_pairs (List[Tuple[int, int]]): List of qubit pairs for CNOT operations.
        """
        for control, target in sparse_pairs:
            qml.CNOT(wires=[control, target])

    def _apply_overlap_block(self, *, g1: int, g2: int, stage: int, x: np.ndarray) -> None:
        """
        Apply an overlapping reuploading (fusion) layer between two adjacent groups.

        For each qubit, a fused rotation is applied using a fixed linear combination of the features from group g1 and group g2:
          combined = w * x[10*g1 + j] + (1 - w) * x[10*g2 + j]
          angle = π * o * combined
        where o is the overlap scaling factor for this stage and w is the fixed weight.

        Args:
            g1 (int): The first group index (e.g., 2 for group 3 in 0-indexing).
            g2 (int): The second group index (e.g., 3 for group 4 in 0-indexing).
            stage (int): The overlapping stage identifier (1 or 2) to select the appropriate parameters.
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Retrieve the overlap scaling factor and weight for this stage
        overlap_factor = self.overlap_scaling[stage - 1]
        weight = self.overlap_weight[stage - 1]

        for qubit in range(self.n_qubits):
            index1 = g1 * 10 + qubit
            index2 = g2 * 10 + qubit
            # Fixed linear combination of the boundary features
            fused_feature = weight * x[index1] + (1 - weight) * x[index2]
            angle = np.pi * overlap_factor * fused_feature
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
