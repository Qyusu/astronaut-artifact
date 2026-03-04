import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Mixed Global Entanglement with Combined CNOT and CPHASE Layers Feature Map.

    This feature map partitions the 80-dimensional PCA-reduced input into eight fixed groups of 10 features each.
    Within each group, each qubit undergoes sequential R_Z and R_X rotations with angles given by π times the feature value
    scaled by fixed PCA-derived factors (s_g), ensuring a linear and non-trainable encoding.
    Local intra-group entanglement is induced via a circular chain of CNOT gates.
    To capture long-range dependencies, two sparse global entanglement stages are inserted after groups 3 and 6.
    Each global stage consists of two complementary layers: a CNOT-based entanglement block (using predetermined qubit
    pairs) and a CPHASE-based entanglement block (implemented with ControlledPhaseShift and a fixed phase of π/4),
    acting on overlapping qubit pairs. Following each global stage, a reuploading layer is applied that re-encodes the data
    via R_Z and R_X rotations with fixed reupload scaling factors (r_k), using an identity mapping for feature order.

    Overall, the circuit is constructed as follows:

      Φ(x) = (∏_{g=1}^{3} U_local^(g)) · [ U_sparse_CNOT^(1) U_sparse_CPHASE^(1) ] · U_reupload^(1) ·
             (∏_{g=4}^{6} U_local^(g)) · [ U_sparse_CNOT^(2) U_sparse_CPHASE^(2) ] · U_reupload^(2) ·
             (∏_{g=7}^{8} U_local^(g))

    where
      U_local^(g) = ⨂_{j=1}^{10} [ R_Z( π * s_g * x[10*(g-1)+j] )  R_X( π * s_g * x[10*(g-1)+j] ) ],
      U_sparse_CNOT^(k) = ∏_{(a,b) in S_k} CNOT_{a,b},
      U_sparse_CPHASE^(k) = ∏_{(c,d) in T_k} ControlledPhaseShift(π/4, c,d),
      U_reupload^(k) = ⨂_{j=1}^{10} [ R_Z( π * r_k * x[j] )  R_X( π * r_k * x[j] ) ],
    with the reuploading stage using the identity mapping (i.e. τ(j) = j).

    Note: The circuit is designed to run on a 10-qubit simulator, so all operations are applied on wires 0 through 9.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: Optional[List[float]] = None,
        reupload_scaling: Optional[List[float]] = None,
        sparse_cnot_pairs_1: Optional[List[Tuple[int, int]]] = None,
        sparse_cphase_pairs_1: Optional[List[Tuple[int, int]]] = None,
        sparse_cnot_pairs_2: Optional[List[Tuple[int, int]]] = None,
        sparse_cphase_pairs_2: Optional[List[Tuple[int, int]]] = None
    ) -> None:
        """
        Initialize the Mixed Global Entanglement with Combined CNOT and CPHASE Layers Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            local_scaling (Optional[List[float]]): List of 8 PCA-derived scaling factors [s1, ..., s8] for local encoding.
                Defaults to ones if not provided.
            reupload_scaling (Optional[List[float]]): List of 2 fixed scaling factors [r1, r2] for the reuploading layers.
                Defaults to ones if not provided.
            sparse_cnot_pairs_1 (Optional[List[Tuple[int, int]]]): Qubit pairs for the first global CNOT entanglement stage.
                Defaults to [(0, 5), (1, 6)] if not provided.
            sparse_cphase_pairs_1 (Optional[List[Tuple[int, int]]]): Qubit pairs for the first global CPHASE entanglement stage.
                Defaults to [(2, 7), (3, 8)] if not provided.
            sparse_cnot_pairs_2 (Optional[List[Tuple[int, int]]]): Qubit pairs for the second global CNOT entanglement stage.
                Defaults to [(0, 4), (5, 9)] if not provided.
            sparse_cphase_pairs_2 (Optional[List[Tuple[int, int]]]): Qubit pairs for the second global CPHASE entanglement stage.
                Defaults to [(1, 7), (2, 8)] if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        if reupload_scaling is None:
            self.reupload_scaling = [1.0, 1.0]
        else:
            if len(reupload_scaling) != 2:
                raise ValueError("reupload_scaling must be a list of 2 floats.")
            self.reupload_scaling = reupload_scaling

        if sparse_cnot_pairs_1 is None:
            self.sparse_cnot_pairs_1 = [(0, 5), (1, 6)]
        else:
            self.sparse_cnot_pairs_1 = sparse_cnot_pairs_1

        if sparse_cphase_pairs_1 is None:
            self.sparse_cphase_pairs_1 = [(2, 7), (3, 8)]
        else:
            self.sparse_cphase_pairs_1 = sparse_cphase_pairs_1

        if sparse_cnot_pairs_2 is None:
            self.sparse_cnot_pairs_2 = [(0, 4), (5, 9)]
        else:
            self.sparse_cnot_pairs_2 = sparse_cnot_pairs_2

        if sparse_cphase_pairs_2 is None:
            self.sparse_cphase_pairs_2 = [(1, 7), (2, 8)]
        else:
            self.sparse_cphase_pairs_2 = sparse_cphase_pairs_2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map circuit using the Mixed Global Entanglement with Combined CNOT and CPHASE Layers design.

        The 80-dimensional input vector is partitioned into eight groups of 10 features each. The circuit proceeds as follows:
          1. Apply local encoding for groups 1 to 3 (groups 0, 1, 2 in 0-indexing).
          2. Apply the first global entanglement stage:
               - CNOT-based sparse entanglement using predefined pairs (sparse_cnot_pairs_1).
               - CPHASE-based sparse entanglement using predefined pairs (sparse_cphase_pairs_1) with a phase of π/4.
          3. Apply the first reuploading layer using reupload_scaling[0] and identity mapping (features 0-9).
          4. Apply local encoding for groups 4 to 6 (groups 3, 4, 5).
          5. Apply the second global entanglement stage:
               - CNOT-based sparse entanglement using sparse_cnot_pairs_2.
               - CPHASE-based sparse entanglement using sparse_cphase_pairs_2 with a phase of π/4.
          6. Apply the second reuploading layer using reupload_scaling[1] and identity mapping (features 0-9).
          7. Apply local encoding for groups 7 and 8 (groups 6, 7).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Local encoding for groups 1 to 3 (0-indexed groups 0, 1, 2)
        for group in range(0, 3):
            self._apply_local_block(group=group, x=x)

        # First global entanglement stage (after group 3)
        self._apply_sparse_global_stage(
            cnot_pairs=self.sparse_cnot_pairs_1,
            cphase_pairs=self.sparse_cphase_pairs_1
        )

        # First reuploading layer
        self._apply_reupload_block(block=1, x=x)

        # Local encoding for groups 4 to 6 (groups 3, 4, 5)
        for group in range(3, 6):
            self._apply_local_block(group=group, x=x)

        # Second global entanglement stage (after group 6)
        self._apply_sparse_global_stage(
            cnot_pairs=self.sparse_cnot_pairs_2,
            cphase_pairs=self.sparse_cphase_pairs_2
        )

        # Second reuploading layer
        self._apply_reupload_block(block=2, x=x)

        # Local encoding for groups 7 and 8 (groups 6, 7)
        for group in range(6, 8):
            self._apply_local_block(group=group, x=x)

    def _apply_local_block(self, *, group: int, x: np.ndarray) -> None:
        """
        Apply local encoding for a specific group.
        Each qubit undergoes R_Z and R_X rotations with angle = π * s_g * x[10*g + j], where s_g is the scaling factor for the group.
        Intra-group entanglement is introduced via a circular chain of CNOT gates.

        Args:
            group (int): Group index (0-7 corresponding to groups 1 to 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        start_idx = group * 10
        for qubit in range(self.n_qubits):
            angle = np.pi * self.local_scaling[group] * x[start_idx + qubit]
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
        # Apply intra-group entanglement via a circular CNOT chain
        self._apply_intra_group_entanglement()

    def _apply_intra_group_entanglement(self) -> None:
        """
        Apply a circular chain of CNOT gates across all qubits to induce local entanglement.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_sparse_global_stage(self, *, cnot_pairs: List[Tuple[int, int]], cphase_pairs: List[Tuple[int, int]]) -> None:
        """
        Apply a global entanglement stage consisting of a CNOT-based layer followed by a CPHASE-based layer.

        Args:
            cnot_pairs (List[Tuple[int, int]]): List of qubit pairs for CNOT operations.
            cphase_pairs (List[Tuple[int, int]]): List of qubit pairs for CPHASE operations.
        """
        # Apply CNOT-based sparse entanglement
        for control, target in cnot_pairs:
            qml.CNOT(wires=[control, target])

        # Apply CPHASE-based sparse entanglement with a fixed phase angle (π/4)
        phase_angle = np.pi / 4
        for control, target in cphase_pairs:
            qml.ControlledPhaseShift(phi=phase_angle, wires=[control, target])

    def _apply_reupload_block(self, *, block: int, x: np.ndarray) -> None:
        """
        Apply a reuploading layer following a global entanglement stage.
        This layer re-encodes the input data using R_Z and R_X rotations with a fixed reupload scaling factor.
        The feature mapping uses the identity, meaning the first 10 features (indices 0-9) are reuploaded.

        Args:
            block (int): Reupload block identifier (1 or 2).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        r = self.reupload_scaling[block - 1]
        for qubit in range(self.n_qubits):
            angle = np.pi * r * x[qubit]  # Identity mapping: τ(j) = j
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
