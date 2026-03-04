import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    CNOT-Only Global Entanglement with Standard Reuploading Feature Map

    This feature map uses an 80-dimensional PCA-reduced input partitioned into eight fixed groups
    of 10 features. For each group, a local encoding is performed by applying sequential R_Z and R_X rotations
    with angles determined by PCA-derived scaling factors. Local entanglement is achieved by intra-group
    CNOT gates. To capture long-range dependencies, two sparse global entanglement stages (using fixed covariance-
    derived CNOT pairings) are inserted after groups 3 and 7. Following each global stage, a standard reuploading
    layer is applied that reintroduces the original encoding for selected groups, thus refreshing the quantum
    state representation.

    The overall circuit structure is given by:
      Φ(x) = (∏_{g=1}^{3} U_local^(g)) · U_global^(1) · U_reupload^(1) · (∏_{g=4}^{7} U_local^(g)) · U_global^(2) · U_reupload^(2) · U_local^(8)

    where for each group g (g = 1, ..., 8):
      U_local^(g) = ⨂_{j=1}^{10} [ R_Z(π · s_g · x[10*(g-1)+j]) R_X(π · s_g · x[10*(g-1)+j]) ],

    and the reuploading layers are defined as:
      U_reupload^(k) = ⨂_{g ∈ G_k} ⨂_{j=1}^{10} [ R_Z(π · r_k · x[10*(g)+j]) R_X(π · r_k · x[10*(g)+j]) ],

    with G_1 = {groups 1,2,3} (i.e. indices 0,1,2) and G_2 = {groups 4,5,6,7} (i.e. indices 3,4,5,6),
    and s_g and r_k are fixed scaling factors provided during initialization.

    Note: Although the design is independent of the number of qubits, it will be executed on a 10-qubit simulator (wires 0-9).
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: Optional[List[float]] = None,    # List of 8 PCA-derived scaling factors, one per group
        global_pairs_1: Optional[List[Tuple[int, int]]] = None,  # CNOT pairs for global entanglement stage 1
        global_pairs_2: Optional[List[Tuple[int, int]]] = None,  # CNOT pairs for global entanglement stage 2
        reupload_scaling: Optional[List[float]] = None,  # List of 2 scaling factors for reupload stages
        reupload_groups_1: Optional[List[int]] = None,   # Group indices for reupload stage 1
        reupload_groups_2: Optional[List[int]] = None    # Group indices for reupload stage 2
    ) -> None:
        """
        Initialize the CNOT-Only Global Entanglement with Standard Reuploading feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            local_scaling (Optional[List[float]]): List of 8 fixed PCA-derived scaling factors for local encoding.
                Defaults to ones if not provided.
            global_pairs_1 (Optional[List[Tuple[int, int]]]): List of qubit pairs for the first global entanglement stage.
                Defaults to [(0, 5), (1, 6)] if not provided.
            global_pairs_2 (Optional[List[Tuple[int, int]]]): List of qubit pairs for the second global entanglement stage.
                Defaults to [(2, 7), (3, 8)] if not provided.
            reupload_scaling (Optional[List[float]]): List of 2 fixed scaling factors for the reuploading layers.
                Defaults to [1.0, 1.0] if not provided.
            reupload_groups_1 (Optional[List[int]]): List of group indices (0-indexed) to refresh after global stage 1.
                Defaults to [0, 1, 2] (i.e. groups 1-3) if not provided.
            reupload_groups_2 (Optional[List[int]]): List of group indices (0-indexed) to refresh after global stage 2.
                Defaults to [3, 4, 5, 6] (i.e. groups 4-7) if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Set local scaling factors for 8 groups (groups 1 to 8)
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

        # Set reupload scaling factors for the two reupload stages
        if reupload_scaling is None:
            self.reupload_scaling = [1.0, 1.0]
        else:
            if len(reupload_scaling) != 2:
                raise ValueError("reupload_scaling must be a list of 2 floats.")
            self.reupload_scaling = reupload_scaling

        # Set group indices for reupload stage 1 (should correspond to groups 1-3, i.e., indices 0,1,2)
        if reupload_groups_1 is None:
            self.reupload_groups_1 = [0, 1, 2]
        else:
            self.reupload_groups_1 = reupload_groups_1

        # Set group indices for reupload stage 2 (should correspond to groups 4-7, i.e., indices 3,4,5,6)
        if reupload_groups_2 is None:
            self.reupload_groups_2 = [3, 4, 5, 6]
        else:
            self.reupload_groups_2 = reupload_groups_2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map using the CNOT-Only Global Entanglement with Standard Reuploading design.

        The 80-dimensional input is divided into 8 groups of 10 features each and processed as follows:
          1. Apply local encoding for groups 1 to 3 (indices 0,1,2)
          2. Apply global entanglement stage 1 (fixed CNOT pairings)
          3. Apply reuploading stage 1 on groups specified in reupload_groups_1
          4. Apply local encoding for groups 4 to 7 (indices 3,4,5,6)
          5. Apply global entanglement stage 2 (fixed CNOT pairings)
          6. Apply reuploading stage 2 on groups specified in reupload_groups_2
          7. Finally, apply local encoding for group 8 (index 7)

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Local encoding for groups 1 to 3 (indices 0, 1, 2)
        for group in range(0, 3):
            self._apply_local_block(group, x)

        # Global entanglement stage 1
        self._apply_global_stage(self.global_pairs_1)

        # Reuploading stage 1 (refresh encoding for groups 1-3)
        self._apply_reupload_stage(reupload_scale=self.reupload_scaling[0], groups=self.reupload_groups_1, x=x)

        # Local encoding for groups 4 to 7 (indices 3,4,5,6)
        for group in range(3, 7):
            self._apply_local_block(group, x)

        # Global entanglement stage 2
        self._apply_global_stage(self.global_pairs_2)

        # Reuploading stage 2 (refresh encoding for groups 4-7)
        self._apply_reupload_stage(reupload_scale=self.reupload_scaling[1], groups=self.reupload_groups_2, x=x)

        # Final local encoding for group 8 (index 7)
        self._apply_local_block(7, x)

    def _apply_local_block(self, group: int, x: np.ndarray) -> None:
        """
        Apply the local encoding for a specific group.

        For group g, each qubit j (0 to n_qubits-1) is rotated by an angle given by:
            angle = π * s_g * x[10*group + j]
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

        # Apply intra-group entanglement (circular chain of CNOTs)
        self._apply_intra_group_entanglement()

    def _apply_intra_group_entanglement(self) -> None:
        """
        Apply intra-group entanglement by performing a circular chain of CNOT gates across all qubits.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_global_stage(self, global_pairs: List[Tuple[int, int]]) -> None:
        """
        Apply a global entanglement stage using fixed CNOT pairings.

        Args:
            global_pairs (List[Tuple[int, int]]): List of qubit pairs for the CNOT operations.
        """
        for control, target in global_pairs:
            qml.CNOT(wires=[control, target])

    def _apply_reupload_stage(self, reupload_scale: float, groups: List[int], x: np.ndarray) -> None:
        """
        Apply the reuploading layer on selected groups. For each specified group, reintroduce the original encoding
        by applying R_Z and R_X rotations using a reuploading scaling factor.

        Args:
            reupload_scale (float): Scaling factor (r_k) for the reuploading rotations.
            groups (List[int]): List of group indices (0-indexed) to which reuploading is applied.
            x (np.ndarray): Input feature vector of shape (80,).
        """
        for group in groups:
            start_idx = group * 10
            for qubit in range(self.n_qubits):
                angle = np.pi * reupload_scale * x[start_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
