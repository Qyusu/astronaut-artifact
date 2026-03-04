import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Tunable Weighted Overlap Reuploading with Fixed Global Stages Feature Map

    This feature map partitions an 80-dimensional PCA-reduced input into eight fixed groups, each containing 10 features.
    For each group g, a local encoding is performed by applying sequential R_Z and R_X rotations with angles given by
    π * s_g * x, where s_g is a PCA-derived scaling factor. Local correlations are captured by intra-group entanglement
    via a circular chain of CNOT gates.

    To capture long-range dependencies, two sparse global entanglement stages – each implemented with predetermined, covariance-
    derived CNOT pairings – are inserted after groups 3 and 6. In each global stage, a Bit Flip Tolerance mechanism is integrated
    by redundantly applying the CNOT operations, thereby mitigating noise effects.

    Immediately following each global stage, an overlapping reuploading module is applied. In these modules, boundary features from
    adjacent groups are fused by applying rotations with angles computed as
          π * o_l * (w_l * x(group_a) + (1 - w_l) * x(group_b)),
    where o_l is a fixed overlap scaling factor and w_l is a tunable weight parameter calibrated via kernel alignment.

    Overall, the circuit implements the transformation:

      Φ(x) = (∏_{g=1}^{3} U_local^(g)) · U_global^(1) · U_overlap^(1) · (∏_{g=4}^{6} U_local^(g)) · U_global^(2) · U_overlap^(2) · (∏_{g=7}^{8} U_local^(g))

    with the following mapping (using 0-indexing for groups):
      - U_local^(g) = ⨂_{j=1}^{10} [ R_Z(π · s_g · x[10*g + j])  R_X(π · s_g · x[10*g + j]) ],
      - U_global^(1) applied after groups 0-2 (i.e. groups 1-3),
      - U_overlap^(1) fusing groups 2 and 3 (i.e. groups 3 and 4),
      - U_local^(g) for groups 3-5 (i.e. groups 4-6),
      - U_global^(2) applied after group 5 (i.e. group 6),
      - U_overlap^(2) fusing groups 5 and 6 (i.e. groups 6 and 7),
      - U_local^(g) for groups 6-7 (i.e. groups 7-8).

    Note: Although the design is independent of the number of qubits, the circuit will be executed on a 10-qubit simulator (wires 0-9).
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: Optional[List[float]] = None,  # List of 8 PCA-derived scaling factors (one per group)
        global_pairs_1: Optional[List[Tuple[int, int]]] = None,  # CNOT pairs for the first global entanglement stage
        global_pairs_2: Optional[List[Tuple[int, int]]] = None,  # CNOT pairs for the second global entanglement stage
        overlap_scaling: Optional[List[float]] = None,  # List of 2 fixed overlap scaling factors for overlap modules
        overlap_weights: Optional[List[float]] = None   # List of 2 tunable weights for the overlapping modules
    ) -> None:
        """
        Initialize the Tunable Weighted Overlap Reuploading with Fixed Global Stages feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            local_scaling (Optional[List[float]]): List of 8 fixed PCA-derived scaling factors for local encoding.
                Defaults to ones if not provided.
            global_pairs_1 (Optional[List[Tuple[int, int]]]): List of qubit pairs for the first global entanglement stage.
                Defaults to [(0, 5), (1, 6)] if not provided.
            global_pairs_2 (Optional[List[Tuple[int, int]]]): List of qubit pairs for the second global entanglement stage.
                Defaults to [(2, 7), (3, 8)] if not provided.
            overlap_scaling (Optional[List[float]]): List of 2 fixed overlap scaling factors for the overlapping modules.
                Defaults to [1.0, 1.0] if not provided.
            overlap_weights (Optional[List[float]]): List of 2 tunable weight parameters for the overlapping modules.
                Defaults to [0.5, 0.5] if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Set PCA-derived local scaling factors for 8 groups
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Set fixed CNOT pairings for global entanglement stage 1 (after groups 1-3)
        if global_pairs_1 is None:
            self.global_pairs_1 = [(0, 5), (1, 6)]
        else:
            self.global_pairs_1 = global_pairs_1

        # Set fixed CNOT pairings for global entanglement stage 2 (after groups 4-6)
        if global_pairs_2 is None:
            self.global_pairs_2 = [(2, 7), (3, 8)]
        else:
            self.global_pairs_2 = global_pairs_2

        # Set overlap scaling factors for overlapping reuploading modules
        if overlap_scaling is None:
            self.overlap_scaling = [1.0, 1.0]
        else:
            if len(overlap_scaling) != 2:
                raise ValueError("overlap_scaling must be a list of 2 floats.")
            self.overlap_scaling = overlap_scaling

        # Set tunable weight parameters for overlapping modules
        if overlap_weights is None:
            self.overlap_weights = [0.5, 0.5]
        else:
            if len(overlap_weights) != 2:
                raise ValueError("overlap_weights must be a list of 2 floats.")
            self.overlap_weights = overlap_weights

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map using the Tunable Weighted Overlap Reuploading with Fixed Global Stages design.

        The 80-dimensional input is divided into 8 groups of 10 features each and processed as follows:
          1. Apply local encoding for groups 1 to 3 (indices 0, 1, 2)
          2. Apply global entanglement stage 1 with integrated Bit Flip Tolerance
          3. Apply overlapping reuploading module 1 to fuse boundary features of groups 3 and 4 (indices 2 and 3)
          4. Apply local encoding for groups 4 to 6 (indices 3, 4, 5)
          5. Apply global entanglement stage 2 with integrated Bit Flip Tolerance
          6. Apply overlapping reuploading module 2 to fuse boundary features of groups 6 and 7 (indices 5 and 6)
          7. Apply local encoding for groups 7 and 8 (indices 6 and 7)

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Local encoding for groups 1 to 3 (0-indexed groups 0, 1, 2)
        for group in range(0, 3):
            self._apply_local_block(group, x)

        # Global entanglement stage 1 with Bit Flip Tolerance
        self._apply_global_stage(self.global_pairs_1)

        # Overlapping reuploading module 1: fuse boundary features of groups 3 and 4 (groups 2 and 3 in 0-indexing)
        self._apply_overlap_stage(
            group_a=2,
            group_b=3,
            overlap_scale=self.overlap_scaling[0],
            weight=self.overlap_weights[0],
            x=x
        )

        # Local encoding for groups 4 to 6 (0-indexed groups 3, 4, 5)
        for group in range(3, 6):
            self._apply_local_block(group, x)

        # Global entanglement stage 2 with Bit Flip Tolerance
        self._apply_global_stage(self.global_pairs_2)

        # Overlapping reuploading module 2: fuse boundary features of groups 6 and 7 (groups 5 and 6 in 0-indexing)
        self._apply_overlap_stage(
            group_a=5,
            group_b=6,
            overlap_scale=self.overlap_scaling[1],
            weight=self.overlap_weights[1],
            x=x
        )

        # Local encoding for groups 7 and 8 (0-indexed groups 6 and 7)
        for group in range(6, 8):
            self._apply_local_block(group, x)

    def _apply_local_block(self, group: int, x: np.ndarray) -> None:
        """
        Apply the local encoding for a specific group.
        
        For group g (0-indexed), for each qubit j, perform:
            R_Z(π * s_g * x[10 * g + j]) followed by
            R_X(π * s_g * x[10 * g + j])
        Then, apply intra-group entanglement via a circular chain of CNOT gates.
        
        Args:
            group (int): Group index (0 to 7 corresponding to groups 1 to 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        start_idx = group * 10
        for qubit in range(self.n_qubits):
            angle = np.pi * self.local_scaling[group] * x[start_idx + qubit]
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])

        # Apply intra-group entanglement (circular chain of CNOT gates)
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
        Apply a global entanglement stage with an integrated Bit Flip Tolerance mechanism by redundantly applying CNOT gates.
        
        Args:
            global_pairs (List[Tuple[int, int]]): List of qubit pairs for the CNOT operations.
        """
        for control, target in global_pairs:
            # First application of the CNOT gate
            qml.CNOT(wires=[control, target])
            # Redundant application for Bit Flip Tolerance (provides noise mitigation)
            qml.CNOT(wires=[control, target])

    def _apply_overlap_stage(self, group_a: int, group_b: int, overlap_scale: float, weight: float, x: np.ndarray) -> None:
        """
        Apply an overlapping reuploading module to fuse boundary features from two adjacent groups.
        
        For each qubit i, compute the rotation angle as:
            angle = π * overlap_scale * (weight * x[group_a * 10 + i] + (1 - weight) * x[group_b * 10 + i])
        and apply the following rotations on qubit i:
            R_Z(angle) followed by R_X(angle).
        
        Args:
            group_a (int): First group index (0-indexed) to be overlapped.
            group_b (int): Second group index (0-indexed) to be overlapped.
            overlap_scale (float): Fixed overlap scaling factor (o_l).
            weight (float): Tunable weight parameter (w_l) for the linear combination of features.
            x (np.ndarray): Input feature vector of shape (80,).
        """
        for qubit in range(self.n_qubits):
            angle = np.pi * overlap_scale * (weight * x[group_a * 10 + qubit] + (1 - weight) * x[group_b * 10 + qubit])
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
