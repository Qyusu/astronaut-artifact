import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Pure CNOT Global with Refined Overlap Reuploading Feature Map

    In this feature map, the 80-dimensional input is divided into eight fixed groups of 10 features each.
    Every group is encoded using a sequence of R_Z and R_X rotations with angles determined as:

        angle = π * s_g * x[10*(g) + j]

    where s_g is a fixed PCA-derived scaling factor for group g (with g ranging from 0 to 7).
    Local intra-group correlations are captured by applying a circular chain of CNOT gates among all qubits.

    To capture long-range correlations, two sparse global entanglement stages are applied using fixed CNOT pairings:
      - U_global^(1) is applied after groups 1-3 (0-indexed groups 0,1,2) using pairs S_1,
      - U_global^(2) is applied after groups 4-6 (0-indexed groups 3,4,5) using pairs S_2.

    At the boundaries between these segments, refined overlapping reuploading modules fuse adjacent boundary features
    via a weighted average of 0.8 (left group) and 0.2 (right group), performed as:

        fused = 0.8 · x[10*g1 + j] + 0.2 · x[10*g2 + j]
        angle = π * o * fused

    where o is a fixed overlap scaling factor. The overall circuit structure is:

      Φ(x) = (∏_{g=1}^{3} U_local^(g)) · U_global^(1) · U_overlap^(1) ·
             (∏_{g=4}^{6} U_local^(g)) · U_global^(2) · U_overlap^(2) ·
             (∏_{g=7}^{8} U_local^(g))

    Although the design is independent of the number of qubits, the implementation will be executed on a 10-qubit simulator
    (wires 0 through 9).
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: Optional[List[float]] = None,  # 8 PCA-derived scaling factors for groups 1-8
        global_pairs_1: Optional[List[Tuple[int, int]]] = None,  # Global entanglement pairs for stage 1
        global_pairs_2: Optional[List[Tuple[int, int]]] = None,  # Global entanglement pairs for stage 2
        overlap_scaling: Optional[List[float]] = None  # Overlap scaling factors for the 2 overlapping layers
    ) -> None:
        """
        Initialize the Pure CNOT Global with Refined Overlap Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            local_scaling (Optional[List[float]]): List of 8 fixed PCA-derived scaling factors for local encoding.
                Defaults to an array of ones if not provided.
            global_pairs_1 (Optional[List[Tuple[int, int]]]): List of qubit pairs for the first global entanglement stage.
                Defaults to [(0, 5), (1, 6)] if not provided.
            global_pairs_2 (Optional[List[Tuple[int, int]]]): List of qubit pairs for the second global entanglement stage.
                Defaults to [(2, 7), (3, 8)] if not provided.
            overlap_scaling (Optional[List[float]]): List of 2 fixed scaling factors for the overlapping reuploading layers.
                Defaults to [1.0, 1.0] if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Initialize local scaling factors for 8 groups
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Set global entanglement pairs for stage 1
        if global_pairs_1 is None:
            self.global_pairs_1 = [(0, 5), (1, 6)]
        else:
            self.global_pairs_1 = global_pairs_1

        # Set global entanglement pairs for stage 2
        if global_pairs_2 is None:
            self.global_pairs_2 = [(2, 7), (3, 8)]
        else:
            self.global_pairs_2 = global_pairs_2

        # Initialize overlap scaling factors for the 2 overlapping layers
        if overlap_scaling is None:
            self.overlap_scaling = [1.0, 1.0]
        else:
            if len(overlap_scaling) != 2:
                raise ValueError("overlap_scaling must be a list of 2 floats.")
            self.overlap_scaling = overlap_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map using the Pure CNOT Global with Refined Overlap Reuploading design.

        The 80-dimensional input is partitioned into eight groups (each with 10 features), and the circuit is applied as:
          1. Local encoding for groups 1 to 3 (0-indexed groups 0, 1, 2),
          2. Global entanglement stage 1 using fixed CNOT pairings,
          3. Overlap layer between groups 3 and 4 (0-indexed groups 2 and 3),
          4. Local encoding for groups 4 to 6 (0-indexed groups 3, 4, 5),
          5. Global entanglement stage 2 using fixed CNOT pairings,
          6. Overlap layer between groups 6 and 7 (0-indexed groups 5 and 6),
          7. Local encoding for groups 7 and 8 (0-indexed groups 6 and 7).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Local encoding for groups 1 to 3 (0-indexed groups 0, 1, 2)
        for group in range(0, 3):
            self._apply_local_block(group, x)

        # Global entanglement stage 1
        self._apply_global_stage(self.global_pairs_1)

        # Overlap layer between group 3 and 4 (0-indexed: groups 2 and 3)
        self._apply_overlap_block(g1=2, g2=3, stage=1, x=x)

        # Local encoding for groups 4 to 6 (0-indexed groups 3, 4, 5)
        for group in range(3, 6):
            self._apply_local_block(group, x)

        # Global entanglement stage 2
        self._apply_global_stage(self.global_pairs_2)

        # Overlap layer between group 6 and 7 (0-indexed: groups 5 and 6)
        self._apply_overlap_block(g1=5, g2=6, stage=2, x=x)

        # Local encoding for groups 7 and 8 (0-indexed groups 6 and 7)
        for group in range(6, 8):
            self._apply_local_block(group, x)

    def _apply_local_block(self, group: int, x: np.ndarray) -> None:
        """
        Apply the local encoding for a specific group.

        For group g, each feature x[10*g + j] for j in 0,...,9 is encoded on every qubit using rotations:
            angle = π * s_g * x[10*g + j]
        followed by intra-group entanglement via a circular chain of CNOT gates.

        Args:
            group (int): Group index (0 to 7 corresponding to groups 1 to 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        start_idx = group * 10
        for qubit in range(self.n_qubits):
            angle = np.pi * self.local_scaling[group] * x[start_idx + qubit]
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])

        # Intra-group entanglement: circular chain of CNOTs
        self._apply_intra_group_entanglement()

    def _apply_intra_group_entanglement(self) -> None:
        """
        Induce intra-group entanglement using a circular chain of CNOT gates across all qubits.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_global_stage(self, global_pairs: List[Tuple[int, int]]) -> None:
        """
        Apply a global entanglement stage using fixed CNOT pairings.

        Args:
            global_pairs (List[Tuple[int, int]]): List of qubit pairs for CNOT operations.
        """
        for control, target in global_pairs:
            qml.CNOT(wires=[control, target])

    def _apply_overlap_block(self, g1: int, g2: int, stage: int, x: np.ndarray) -> None:
        """
        Apply the refined overlapping reuploading block between two adjacent groups.

        For each qubit, a weighted fusion of boundary features is performed:
            fused = 0.8 * x[10*g1 + j] + 0.2 * x[10*g2 + j]
            angle = π * o * fused
        where o is the fixed overlap scaling factor for the specified stage.

        Args:
            g1 (int): First group index (e.g., 2 for group 3 in 0-indexing).
            g2 (int): Second group index (e.g., 3 for group 4 in 0-indexing).
            stage (int): Overlap stage identifier (1 or 2) to select the appropriate scaling factor.
            x (np.ndarray): Input feature vector of shape (80,).
        """
        overlap_factor = self.overlap_scaling[stage - 1]
        weight_left = 0.8
        weight_right = 0.2
        for qubit in range(self.n_qubits):
            index1 = g1 * 10 + qubit
            index2 = g2 * 10 + qubit
            fused_feature = weight_left * x[index1] + weight_right * x[index2]
            angle = np.pi * overlap_factor * fused_feature
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
