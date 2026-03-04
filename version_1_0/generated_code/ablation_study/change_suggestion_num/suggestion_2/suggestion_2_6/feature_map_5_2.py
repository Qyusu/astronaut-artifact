import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """
    Dynamic Covariance Grouping with Enhanced Triple-Axis Reupload feature map.

    This feature map processes an 80-dimensional, PCA-reduced input that is first reordered based on covariance analysis.
    The reordered data is partitioned into eight groups of 10 features each. For each group, local encoding is performed
    via sequential R_Z and R_X rotations with angles defined as π multiplied by the feature value and a fixed PCA-derived
    scaling factor (s_g). Intra-group entanglement is enforced through a circular chain of CNOT gates.

    After processing groups 1-3, a sparse global entanglement block (U_sparse^(A)) is applied, followed by an
    enhanced reuploading stage (U_reupload^(A)) that applies triple-axis rotations (R_Z, R_X, and R_Y) using the first 10
    features of the reordered input and predetermined scaling factors (r_A and t_A). This is then followed by local encoding
    for groups 4-6, a second sparse entanglement block (U_sparse^(B)), a second reuploading stage (U_reupload^(B)) with
    its own predetermined scaling parameters (r_B and t_B), and finally local encoding for groups 7-8.

    The overall circuit is structured as:
      Φ(x) = (∏(g=1 to 3) U_local^(g)) · U_sparse^(A) · U_reupload^(A) · (∏(g=4 to 6) U_local^(g)) · U_sparse^(B) · U_reupload^(B) · (∏(g=7 to 8) U_local^(g))
    where
      U_local^(g) = ⊗[j=1 to 10] [ R_Z(π * s_g * x[π(10(g-1)+j)]) R_X(π * s_g * x[π(10(g-1)+j)]) ],
      U_sparse^(A/B) = ∏[(a, b) ∈ S_(A/B)] CNOT_(a,b), and
      U_reupload^(A/B) = ⊗[j=1 to 10] [ R_Z(π * r_(A/B) * x[π(j)]) R_X(π * r_(A/B) * x[π(j)]) R_Y(π * t_(A/B) * x[π(j)]) ].
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: List[float] = None,
        reupload_scaling_r_A: float = 1.0,
        reupload_scaling_t_A: float = 1.0,
        reupload_scaling_r_B: float = 1.0,
        reupload_scaling_t_B: float = 1.0,
        sparse_pairs_A: List[Tuple[int, int]] = None,
        sparse_pairs_B: List[Tuple[int, int]] = None,
        permutation: List[int] = None,
    ) -> None:
        """
        Initialize the Dynamic Covariance Grouping with Enhanced Triple-Axis Reupload feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            local_scaling (List[float], optional): Scaling factors for the 8 local encoding groups. Defaults to an array of ones.
            reupload_scaling_r_A (float, optional): Scaling factor for R_Z and R_X rotations in reupload block A. Defaults to 1.0.
            reupload_scaling_t_A (float, optional): Scaling factor for R_Y rotation in reupload block A. Defaults to 1.0.
            reupload_scaling_r_B (float, optional): Scaling factor for R_Z and R_X rotations in reupload block B. Defaults to 1.0.
            reupload_scaling_t_B (float, optional): Scaling factor for R_Y rotation in reupload block B. Defaults to 1.0.
            sparse_pairs_A (List[Tuple[int, int]], optional): Qubit pairs for sparse entanglement block A. Defaults to [(0, 5), (1, 6)].
            sparse_pairs_B (List[Tuple[int, int]], optional): Qubit pairs for sparse entanglement block B. Defaults to [(2, 7), (3, 8)].
            permutation (List[int], optional): Permutation of indices for reordering the 80 input features based on covariance analysis. Defaults to the identity permutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Expecting 8 groups for 80 features (each group with 10 features)
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        self.reupload_scaling_r_A: float = reupload_scaling_r_A
        self.reupload_scaling_t_A: float = reupload_scaling_t_A
        self.reupload_scaling_r_B: float = reupload_scaling_r_B
        self.reupload_scaling_t_B: float = reupload_scaling_t_B

        if sparse_pairs_A is None:
            self.sparse_pairs_A: List[Tuple[int, int]] = [(0, 5), (1, 6)]
        else:
            self.sparse_pairs_A = sparse_pairs_A

        if sparse_pairs_B is None:
            self.sparse_pairs_B: List[Tuple[int, int]] = [(2, 7), (3, 8)]
        else:
            self.sparse_pairs_B = sparse_pairs_B

        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("permutation must be a list of 80 integers.")
            self.permutation = np.array(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dynamic Covariance Grouping with Enhanced Triple-Axis Reupload feature map.

        The 80-dimensional input is reordered based on covariance analysis and split into 8 groups of 10 features.
        Groups 1-3, 4-6, and 7-8 are processed with local encoding using R_Z and R_X rotations,
        interleaved with sparse global entanglement and enhanced reuploading layers to capture both short-
        and long-range feature correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Reorder input features using the covariance-based permutation
        x_reordered = x[self.permutation]

        # Process groups 1 to 3 (group indices 0, 1, 2)
        for group in range(0, 3):
            self._apply_local_block(group, x_reordered)

        # Apply first sparse global entanglement block (Block A)
        self._apply_sparse_entanglement(self.sparse_pairs_A)

        # Apply enhanced reuploading layer for Block A using the first 10 features
        self._apply_reupload_block('A', x_reordered)

        # Process groups 4 to 6 (group indices 3, 4, 5)
        for group in range(3, 6):
            self._apply_local_block(group, x_reordered)

        # Apply second sparse global entanglement block (Block B)
        self._apply_sparse_entanglement(self.sparse_pairs_B)

        # Apply enhanced reuploading layer for Block B using the first 10 features
        self._apply_reupload_block('B', x_reordered)

        # Process groups 7 and 8 (group indices 6 and 7)
        for group in range(6, 8):
            self._apply_local_block(group, x_reordered)

    def _apply_local_block(self, group: int, x_reordered: np.ndarray) -> None:
        """
        Apply local encoding for a given group by performing R_Z and R_X rotations followed by intra-group entanglement.

        Args:
            group (int): Group index (0 to 7 corresponding to groups 1 to 8).
            x_reordered (np.ndarray): Reordered input feature vector of shape (80,).
        """
        start_idx = group * 10  # Each group encompasses 10 features
        for qubit in range(self.n_qubits):
            feature_val = x_reordered[start_idx + qubit]
            angle = np.pi * self.local_scaling[group] * feature_val
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
        
        # Intra-group entanglement via a circular chain of CNOT gates
        self._apply_local_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply intra-group entanglement using a circular chain of CNOT gates across all qubits.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_sparse_entanglement(self, pairs: List[Tuple[int, int]]) -> None:
        """
        Apply sparse global entanglement using predetermined qubit pairings.

        Args:
            pairs (List[Tuple[int, int]]): List of qubit pairs on which to apply CNOT gates.
        """
        for control, target in pairs:
            qml.CNOT(wires=[control, target])

    def _apply_reupload_block(self, block: str, x_reordered: np.ndarray) -> None:
        """
        Apply the enhanced reuploading layer with triple-axis rotations (R_Z, R_X, R_Y) using the first 10 features
        of the reordered input.

        Args:
            block (str): Identifier for the reupload block ('A' or 'B').
            x_reordered (np.ndarray): Reordered input feature vector of shape (80,).
        """
        # Use the first 10 features from the reordered input for the reuploading layer
        for qubit in range(self.n_qubits):
            feature_val = x_reordered[qubit]
            if block == 'A':
                angle_r = np.pi * self.reupload_scaling_r_A * feature_val
                angle_t = np.pi * self.reupload_scaling_t_A * feature_val
            elif block == 'B':
                angle_r = np.pi * self.reupload_scaling_r_B * feature_val
                angle_t = np.pi * self.reupload_scaling_t_B * feature_val
            else:
                raise ValueError("Unknown reupload block type. Must be 'A' or 'B'.")

            qml.RZ(phi=angle_r, wires=[qubit])
            qml.RX(phi=angle_r, wires=[qubit])
            qml.RY(phi=angle_t, wires=[qubit])
