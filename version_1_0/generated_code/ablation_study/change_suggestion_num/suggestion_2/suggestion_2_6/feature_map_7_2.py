import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Fixed Reordering with Double Reuploading Feature Map.

    In this approach, the 80-dimensional PCA-reduced input is split into eight groups of 10 features each.
    Each group g (g = 1,...,8) is locally encoded by applying sequential R_Z and R_X rotations with fixed
    PCA-derived scaling factors s_g, followed by intra-group entanglement via a CNOT chain.
    To capture long-range dependencies, sparse global entanglement stages (using fixed qubit pairings) are
    inserted after group 3 and group 7. In addition, three reuploading stages are interleaved after groups
    2, 4, and 6. Each reuploading block reintroduces the data from one of the groups (group 2, group 4, and
    group 6, respectively) using fixed R_Z and R_X rotations with reupload scaling factors r_k.

    The overall circuit is defined by the formula:

      Φ(x) = (U_local^(1) · U_local^(2)) · U_reupload^(1) · U_local^(3) · U_sparse^(1) · U_local^(4) ·
             U_reupload^(2) · (U_local^(5) · U_local^(6)) · U_reupload^(3) · U_local^(7) · U_sparse^(2) ·
             U_local^(8)

    where
      U_local^(g) = ⨂[j=1 to 10] [ R_Z(π * s_g * x[10*(g-1)+j])  R_X(π * s_g * x[10*(g-1)+j]) ],
      U_sparse^(k) = ∏_{(a,b) in S_k} CNOT(control=a, target=b), and
      U_reupload^(k) = ⨂[j in G_k] [ R_Z(π * r_k * x[j])  R_X(π * r_k * x[j]) ],
    with the reupload groups defined as:
      G_1 = indices 10 to 19 (i.e. group 2),
      G_2 = indices 30 to 39 (i.e. group 4), and
      G_3 = indices 50 to 59 (i.e. group 6).

    Note:
      - By design, each local encoding block is supplemented with intra-group entanglement via a circular
        chain of CNOT gates.
      - Sparse entanglement stages (U_sparse^(1) and U_sparse^(2)) are applied after groups 3 and 7 respectively.
      - The circuit is built to run on a 10-qubit simulator, hence all operations act on wires 0 to 9.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: Optional[List[float]] = None,
        reupload_scaling: Optional[List[float]] = None,
        sparse_pairs_1: Optional[List[Tuple[int, int]]] = None,
        sparse_pairs_2: Optional[List[Tuple[int, int]]] = None
    ) -> None:
        """
        Initialize the Optimized Fixed Reordering with Double Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            local_scaling (Optional[List[float]]): List of 8 fixed scaling factors [s1,...,s8] for local encoding.
                Defaults to ones if not provided.
            reupload_scaling (Optional[List[float]]): List of 3 fixed scaling factors [r1, r2, r3] for the three
                reuploading stages. Defaults to ones if not provided.
            sparse_pairs_1 (Optional[List[Tuple[int, int]]]): Qubit pairings for the first sparse entanglement stage
                (applied after group 3). Defaults to [(0, 5), (1, 6)] if not provided.
            sparse_pairs_2 (Optional[List[Tuple[int, int]]]): Qubit pairings for the second sparse entanglement stage
                (applied after group 7). Defaults to [(2, 7), (3, 8)] if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set fixed local scaling factors (s1 to s8) for 8 groups
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Set fixed reupload scaling factors (r1, r2, r3) for the 3 reupload blocks
        if reupload_scaling is None:
            self.reupload_scaling = [1.0, 1.0, 1.0]
        else:
            if len(reupload_scaling) != 3:
                raise ValueError("reupload_scaling must be a list of 3 floats.")
            self.reupload_scaling = reupload_scaling

        # Set sparse entanglement pairings
        if sparse_pairs_1 is None:
            self.sparse_pairs_1 = [(0, 5), (1, 6)]
        else:
            self.sparse_pairs_1 = sparse_pairs_1
        if sparse_pairs_2 is None:
            self.sparse_pairs_2 = [(2, 7), (3, 8)]
        else:
            self.sparse_pairs_2 = sparse_pairs_2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map circuit using the Optimized Fixed Reordering with Double Reuploading design.

        The input x (an 80-dimensional vector) is partitioned into eight groups of 10 features each. The circuit
        proceeds as follows:
          1. Apply local encoding for groups 1 and 2 (using features indices 0-9 and 10-19).
          2. Apply the first reuploading layer (reuploading group 2: features 10-19) using fixed R_Z and R_X.
          3. Apply local encoding for group 3 (features 20-29).
          4. Apply the first sparse entanglement stage using fixed qubit pairings.
          5. Apply local encoding for group 4 (features 30-39).
          6. Apply the second reuploading layer (reuploading group 4: features 30-39).
          7. Apply local encoding for groups 5 and 6 (features 40-49 and 50-59).
          8. Apply the third reuploading layer (reuploading group 6: features 50-59).
          9. Apply local encoding for group 7 (features 60-69).
         10. Apply the second sparse entanglement stage using fixed qubit pairings.
         11. Apply local encoding for group 8 (features 70-79).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Groups 1 and 2 (indices 0 and 1 corresponding to features 0-9 and 10-19)
        for group in [0, 1]:
            self._apply_local_block(group=group, x=x)

        # First reuploading stage (using features from group 2, indices 10-19)
        self._apply_reupload_block(block=1, x=x)

        # Group 3 (features 20-29)
        self._apply_local_block(group=2, x=x)

        # First sparse entanglement stage (after group 3)
        self._apply_sparse_entanglement(pairs=self.sparse_pairs_1)

        # Group 4 (features 30-39)
        self._apply_local_block(group=3, x=x)

        # Second reuploading stage (using features from group 4, indices 30-39)
        self._apply_reupload_block(block=2, x=x)

        # Groups 5 and 6 (features 40-49 and 50-59)
        for group in [4, 5]:
            self._apply_local_block(group=group, x=x)

        # Third reuploading stage (using features from group 6, indices 50-59)
        self._apply_reupload_block(block=3, x=x)

        # Group 7 (features 60-69)
        self._apply_local_block(group=6, x=x)

        # Second sparse entanglement stage (after group 7)
        self._apply_sparse_entanglement(pairs=self.sparse_pairs_2)

        # Group 8 (features 70-79)
        self._apply_local_block(group=7, x=x)

    def _apply_local_block(self, *, group: int, x: np.ndarray) -> None:
        """
        Apply local encoding for a specific group using fixed R_Z and R_X rotations and intra-group entanglement.

        For group g (0-indexed), the features used are x[10*g] to x[10*g + 9], and the rotation angle is computed as
          angle = π * s_g * feature_value
        After the rotations, a circular chain of CNOTs is applied to induce intra-group entanglement.

        Args:
            group (int): Group index (0 to 7 corresponding to groups 1 to 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        start_idx = group * 10
        for qubit in range(self.n_qubits):
            feature_val = x[start_idx + qubit]
            angle = np.pi * self.local_scaling[group] * feature_val
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
        
        # Intra-group entanglement: apply a circular chain of CNOTs
        self._apply_local_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply a circular chain of CNOT gates to induce intra-group entanglement across all qubits.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_sparse_entanglement(self, *, pairs: List[Tuple[int, int]]) -> None:
        """
        Apply sparse global entanglement using fixed qubit pairings.

        Args:
            pairs (List[Tuple[int, int]]): List of tuples (control, target) for CNOT operations.
        """
        for control, target in pairs:
            qml.CNOT(wires=[control, target])

    def _apply_reupload_block(self, *, block: int, x: np.ndarray) -> None:
        """
        Apply a reuploading stage to refresh the data encoding.

        There are three reupload blocks:
          - Block 1 reuploads features from group 2 (indices 10-19).
          - Block 2 reuploads features from group 4 (indices 30-39).
          - Block 3 reuploads features from group 6 (indices 50-59).

        For each qubit, the rotation angle is computed as:
            angle = π * r * feature_value
        where r is the corresponding reupload scaling factor.

        Args:
            block (int): Identifier for the reupload block (1, 2, or 3).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if block == 1:
            r = self.reupload_scaling[0]
            start_idx = 10  # group 2 features
        elif block == 2:
            r = self.reupload_scaling[1]
            start_idx = 30  # group 4 features
        elif block == 3:
            r = self.reupload_scaling[2]
            start_idx = 50  # group 6 features
        else:
            raise ValueError("Reupload block identifier must be 1, 2, or 3.")

        for qubit in range(self.n_qubits):
            feature_val = x[start_idx + qubit]
            angle = np.pi * r * feature_val
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
