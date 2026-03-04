import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """
    Covariance-Driven Triple-Axis Reupload Map feature map.

    This feature map first reorders an 80-dimensional PCA-reduced input based on offline covariance metrics and
    splits it into 8 groups of 10 features each. Within each group, local encoding is performed by applying
    R_Z and R_X rotations with angles computed as π times the feature value scaled by a PCA-derived factor,
    followed by local entanglement via a circular chain of CNOT gates. After groups 3 and 6, sparse global
    entanglement blocks are introduced using predetermined qubit pairings to capture long-range correlations.
    Following each sparse entanglement stage, an enhanced reuploading layer is applied where each qubit
    undergoes rotations about R_Z, R_X, and an added R_Y axis with scaling factors derived from covariance
    eigenanalysis. The design is strictly linear and non-trainable, making it robust for NISQ hardware.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: List[float] = None,
        reupload_scaling_r: List[float] = None,
        reupload_scaling_t: List[float] = None,
        sparse_pairs_1: List[Tuple[int, int]] = None,
        sparse_pairs_2: List[Tuple[int, int]] = None,
        permutation: List[int] = None,
    ) -> None:
        """
        Initialize the Covariance-Driven Triple-Axis Reupload Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10).
            local_scaling (List[float], optional): Scaling factors for the 8 local encoding layers. Defaults to ones.
            reupload_scaling_r (List[float], optional): Scaling factors for the 2 reuploading layers (for R_Z and R_X rotations). Defaults to ones.
            reupload_scaling_t (List[float], optional): Scaling factors for the 2 reuploading layers (for R_Y rotations). Defaults to ones.
            sparse_pairs_1 (List[Tuple[int, int]], optional): Qubit pairs for the first sparse entanglement block. Defaults to [(0, 5), (1, 6)].
            sparse_pairs_2 (List[Tuple[int, int]], optional): Qubit pairs for the second sparse entanglement block. Defaults to [(2, 7), (3, 8)].
            permutation (List[int], optional): A permutation of indices for reordering the 80 input features based on covariance analysis.
                Defaults to the identity permutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set local scaling factors for 8 local encoding layers
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Set reuploading scaling factors for 2 reupload layers (for R_Z and R_X rotations)
        if reupload_scaling_r is None:
            self.reupload_scaling_r = np.ones(2)
        else:
            if len(reupload_scaling_r) != 2:
                raise ValueError("reupload_scaling_r must be a list of 2 floats.")
            self.reupload_scaling_r = np.array(reupload_scaling_r)

        # Set reuploading scaling factors for R_Y rotations for 2 reupload layers
        if reupload_scaling_t is None:
            self.reupload_scaling_t = np.ones(2)
        else:
            if len(reupload_scaling_t) != 2:
                raise ValueError("reupload_scaling_t must be a list of 2 floats.")
            self.reupload_scaling_t = np.array(reupload_scaling_t)

        # Set sparse entanglement pairs for global entanglement blocks
        if sparse_pairs_1 is None:
            self.sparse_pairs_1: List[Tuple[int, int]] = [(0, 5), (1, 6)]
        else:
            self.sparse_pairs_1 = sparse_pairs_1

        if sparse_pairs_2 is None:
            self.sparse_pairs_2: List[Tuple[int, int]] = [(2, 7), (3, 8)]
        else:
            self.sparse_pairs_2 = sparse_pairs_2

        # Set permutation for reordering input features
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("permutation must be a list of 80 integers.")
            self.permutation = np.array(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Covariance-Driven Triple-Axis Reupload Map feature map.

        The 80-dimensional input is reordered based on covariance metrics and split into 8 groups of 10 features.
        For groups 1-3, local encoding is done with R_Z and R_X rotations (scaled by s_g) followed by
        local entanglement using a circular CNOT chain. Then, a sparse global entanglement block is applied,
        followed by a reuploading layer that performs triple-axis rotations (R_Z, R_X, R_Y) using scaling factors
        r_k and t_k on the first 10 features of the reordered input. This sequence repeats for groups 4-6
        and groups 7-8, with appropriate sparse and reupload layers in between.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Reorder input based on covariance-derived permutation
        x_reordered = x[self.permutation]

        # Process groups 1 to 3 (indices 0,1,2)
        for group in range(0, 3):
            self._apply_local_block(group, x_reordered)

        # Apply first sparse global entanglement block
        self._apply_sparse_entanglement(self.sparse_pairs_1)

        # Apply first reuploading layer using the first 10 features of the reordered input
        self._apply_reupload_block(block_index=0, x_reordered=x_reordered)

        # Process groups 4 to 6 (indices 3,4,5)
        for group in range(3, 6):
            self._apply_local_block(group, x_reordered)

        # Apply second sparse global entanglement block
        self._apply_sparse_entanglement(self.sparse_pairs_2)

        # Apply second reuploading layer using the first 10 features of the reordered input
        self._apply_reupload_block(block_index=1, x_reordered=x_reordered)

        # Process groups 7 to 8 (indices 6,7)
        for group in range(6, 8):
            self._apply_local_block(group, x_reordered)

    def _apply_local_block(self, group: int, x_reordered: np.ndarray) -> None:
        """
        Apply local encoding for a given group.

        For group g, local encoding is performed by applying R_Z and R_X rotations on each qubit with an angle
        computed as π * s_g * (feature value), followed by local entanglement via a circular CNOT chain.

        Args:
            group (int): Group index (0 to 7).
            x_reordered (np.ndarray): The reordered input feature vector of shape (80,).
        """
        start_idx = group * self.n_qubits  # Each group contains 10 features
        for qubit in range(self.n_qubits):
            angle = np.pi * self.local_scaling[group] * x_reordered[start_idx + qubit]
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])

        # Apply local entanglement within the group using a circular chain of CNOT gates
        self._apply_local_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply local entanglement using a circular chain of CNOT gates on all qubits.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_reupload_block(self, block_index: int, x_reordered: np.ndarray) -> None:
        """
        Apply the reuploading layer with triple-axis rotations (R_Z, R_X, R_Y) on the first 10 features of the reordered input.

        Args:
            block_index (int): Index of the reuploading block (0 for first, 1 for second).
            x_reordered (np.ndarray): The reordered input feature vector of shape (80,).
        """
        # Use the first 10 features from the reordered input for the reuploading layer
        for qubit in range(self.n_qubits):
            feature_value = x_reordered[qubit]
            angle_r = np.pi * self.reupload_scaling_r[block_index] * feature_value
            angle_t = np.pi * self.reupload_scaling_t[block_index] * feature_value
            qml.RZ(phi=angle_r, wires=[qubit])
            qml.RX(phi=angle_r, wires=[qubit])
            qml.RY(phi=angle_t, wires=[qubit])

    def _apply_sparse_entanglement(self, pairs: List[Tuple[int, int]]) -> None:
        """
        Apply sparse global entanglement using predetermined qubit pairings.

        Args:
            pairs (List[Tuple[int, int]]): List of qubit pairs on which to apply CNOT gates.
        """
        for control, target in pairs:
            qml.CNOT(wires=[control, target])
