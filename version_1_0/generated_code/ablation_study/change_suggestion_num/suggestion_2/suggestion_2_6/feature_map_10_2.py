import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Variable Boundary Fusion with Optimized Global Placement Feature Map

    This feature map divides an 80-dimensional input (obtained via PCA) into eight fixed groups of 10 features.
    Each group is locally encoded via sequential R_Z and R_X rotations scaled by non-trainable, PCA-derived factors, 
    and intra-group correlations are reinforced using a circular chain of CNOT gates. 

    To integrate long-range information, sparse global entanglement stages are applied after groups 3 and 6 using 
    predetermined, covariance-derived CNOT pairings. At the boundaries between adjacent groups, a variable boundary 
    fusion (overlap) module linearly fuses corresponding features by averaging them using a weighted combination. 
    The fusion weight can be preset (e.g., 0.7 or 0.6) or computed dynamically based on the relative variances of the 
    adjoining groups. 

    Optionally, a linear noise mitigation operator (M_noise) implementing a Bit Flip Tolerance strategy can be applied 
    to the output of each fusion module. The threshold parameter d for noise mitigation is calibrated as a linear 
    function of the total number of qubits.

    The overall unitary mapping is given by:
      Φ(x) = (∏_{g=1}^{3} U_local^(g)) · U_global^(1) · U_overlap^(1) · (∏_{g=4}^{6} U_local^(g)) · U_global^(2) · U_overlap^(2) · (∏_{g=7}^{8} U_local^(g)),
    where:
      U_local^(g)   = ⨂_{j=1}^{10} [ R_Z(π · s_g · x[10*(g-1)+j])  R_X(π · s_g · x[10*(g-1)+j]) ],
      U_global^(k)  = ∏_{(a,b) ∈ S_k} CNOT_{a,b},
      U_overlap^(l) = ⨂_{i=1}^{10} [ R_Z(π · o_l · (w_l · x[group_a,i] + (1-w_l) · x[group_b,i]))  R_X(π · o_l · (w_l · x[group_a,i] + (1-w_l) · x[group_b,i])) ].

    Note: Although the design is independent of qubit count, this circuit is intended to run on a 10-qubit simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: Optional[List[float]] = None,           # List of 8 PCA-derived scaling factors (one per group)
        global_pairs_1: Optional[List[Tuple[int, int]]] = None,  # CNOT pairs for the first global entanglement stage
        global_pairs_2: Optional[List[Tuple[int, int]]] = None,  # CNOT pairs for the second global entanglement stage
        overlap_scaling: Optional[List[float]] = None,           # Overlap scaling factors for the fusion modules (2 values)
        overlap_weights: Optional[List[float]] = None,           # Preset fusion weights (2 values) for adjacent group fusion
        noise_mitigation: bool = False,                          # Flag to apply the noise mitigation operator M_noise
        threshold: Optional[float] = None,                       # Threshold d for noise mitigation; if None, set to 0.1 * n_qubits
        dynamic_weights: bool = False                            # If True, compute fusion weights based on group variances
    ) -> None:
        """
        Initialize the Variable Boundary Fusion with Optimized Global Placement feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            local_scaling (Optional[List[float]]): List of 8 non-trainable PCA-derived scaling factors for local encoding.
                Defaults to ones if not provided.
            global_pairs_1 (Optional[List[Tuple[int, int]]]): CNOT pairs for the first global entanglement stage.
                Defaults to [(0, 5), (1, 6)] if not provided.
            global_pairs_2 (Optional[List[Tuple[int, int]]]): CNOT pairs for the second global entanglement stage.
                Defaults to [(2, 7), (3, 8)] if not provided.
            overlap_scaling (Optional[List[float]]): List of 2 overlap scaling factors for the fusion modules.
                Defaults to [1.0, 1.0] if not provided.
            overlap_weights (Optional[List[float]]): List of 2 preset fusion weights for the fusion modules.
                Defaults to [0.7, 0.6] if not provided.
            noise_mitigation (bool): Whether to apply a noise mitigation operator after the fusion modules.
            threshold (Optional[float]): The threshold parameter d for noise mitigation. If not provided,
                                         it is set to 0.1 * n_qubits.
            dynamic_weights (bool): If True, compute fusion weights dynamically based on the variances of adjacent groups.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Set local PCA-derived scaling factors for 8 groups
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Set fixed CNOT pairings for global entanglement stage 1
        if global_pairs_1 is None:
            self.global_pairs_1 = [(0, 5), (1, 6)]
        else:
            self.global_pairs_1 = global_pairs_1

        # Set fixed CNOT pairings for global entanglement stage 2
        if global_pairs_2 is None:
            self.global_pairs_2 = [(2, 7), (3, 8)]
        else:
            self.global_pairs_2 = global_pairs_2

        # Set overlap parameters for the fusion modules
        if overlap_scaling is None:
            self.overlap_scaling = [1.0, 1.0]
        else:
            if len(overlap_scaling) != 2:
                raise ValueError("overlap_scaling must be a list of 2 floats.")
            self.overlap_scaling = overlap_scaling

        if overlap_weights is None:
            self.overlap_weights = [0.7, 0.6]
        else:
            if len(overlap_weights) != 2:
                raise ValueError("overlap_weights must be a list of 2 floats.")
            self.overlap_weights = overlap_weights

        self.noise_mitigation = noise_mitigation
        if threshold is None:
            self.threshold = 0.1 * n_qubits
        else:
            self.threshold = threshold

        self.dynamic_weights = dynamic_weights

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum feature map using the Variable Boundary Fusion with Optimized Global Placement design.

        The 80-dimensional input is split into 8 groups (each of 10 features) and processed as follows:
          1. Apply local encoding (R_Z and R_X rotations scaled by PCA factors) with intra-group CNOT entanglement for groups 1-3 (0-indexed 0-2).
          2. Apply global entanglement stage 1 using fixed CNOT pairs.
          3. Fuse the boundary between groups 3 and 4 (0-indexed groups 2 and 3) via an overlap fusion module (with optional noise mitigation).
          4. Apply local encoding for groups 4-6 (0-indexed 3-5).
          5. Apply global entanglement stage 2 using fixed CNOT pairs.
          6. Fuse the boundary between groups 6 and 7 (0-indexed groups 5 and 6) via a second overlap fusion module (with optional noise mitigation).
          7. Finally, apply local encoding for groups 7 and 8 (0-indexed 6-7).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 features.")

        # Local encoding for groups 1 to 3 (groups 0, 1, 2)
        for group in range(0, 3):
            self._apply_local_block(group, x)

        # Global entanglement stage 1
        self._apply_global_stage(self.global_pairs_1)

        # Overlap fusion module 1 between groups 3 and 4 (0-indexed groups 2 and 3)
        self._apply_overlap_stage(group_a=2, group_b=3, overlap_idx=0, x=x)

        # Local encoding for groups 4 to 6 (groups 3, 4, 5)
        for group in range(3, 6):
            self._apply_local_block(group, x)

        # Global entanglement stage 2
        self._apply_global_stage(self.global_pairs_2)

        # Overlap fusion module 2 between groups 6 and 7 (0-indexed groups 5 and 6)
        self._apply_overlap_stage(group_a=5, group_b=6, overlap_idx=1, x=x)

        # Local encoding for groups 7 and 8 (groups 6 and 7)
        for group in range(6, 8):
            self._apply_local_block(group, x)

    def _apply_local_block(self, group: int, x: np.ndarray) -> None:
        """
        Apply the local encoding for a specific group.

        For group g (0-indexed), perform for each qubit i:
            R_Z(π * s_g * x[group*10 + i]) then R_X(π * s_g * x[group*10 + i]).
        Follow with intra-group entanglement via a circular chain of CNOT gates.

        Args:
            group (int): Group index (0 to 7 corresponding to groups 1 to 8).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        start_idx = group * 10
        for i in range(self.n_qubits):
            angle = np.pi * self.local_scaling[group] * x[start_idx + i]
            qml.RZ(phi=angle, wires=[i])
            qml.RX(phi=angle, wires=[i])

        self._apply_intra_group_entanglement()

    def _apply_intra_group_entanglement(self) -> None:
        """
        Apply intra-group entanglement by forming a circular chain of CNOT gates across all qubits.
        """
        for i in range(self.n_qubits):
            target = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, target])

    def _apply_global_stage(self, global_pairs: List[Tuple[int, int]]) -> None:
        """
        Apply a global entanglement stage using fixed CNOT pairings.

        Args:
            global_pairs (List[Tuple[int, int]]): List of qubit pairs for the CNOT operations.
        """
        for control, target in global_pairs:
            qml.CNOT(wires=[control, target])

    def _apply_overlap_stage(self, group_a: int, group_b: int, overlap_idx: int, x: np.ndarray) -> None:
        """
        Apply the overlapping fusion module to fuse boundary features between two adjacent groups.

        For each qubit i, compute the fused feature as a weighted average:
            fused_feature = w * x[group_a*10 + i] + (1 - w) * x[group_b*10 + i],
        with w either preset or dynamically computed from the variances of the two groups. 
        Then apply rotations:
            R_Z(π * o * fused_feature) followed by R_X(π * o * fused_feature),
        where o is the overlap scaling factor for this module.

        Optionally, if noise mitigation is enabled, apply a noise mitigation operator M_noise
        to the output of the fusion module.

        Args:
            group_a (int): First group index (0-indexed) for fusion.
            group_b (int): Second group index (0-indexed) for fusion.
            overlap_idx (int): Index (0 or 1) to select the appropriate overlap parameters.
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine fusion weight
        if self.dynamic_weights:
            var_a = np.var(x[group_a*10: group_a*10 + 10])
            var_b = np.var(x[group_b*10: group_b*10 + 10])
            fusion_weight = var_a / (var_a + var_b + 1e-7)
        else:
            fusion_weight = self.overlap_weights[overlap_idx]

        o_scale = self.overlap_scaling[overlap_idx]
        for i in range(self.n_qubits):
            fused_feature = fusion_weight * x[group_a*10 + i] + (1 - fusion_weight) * x[group_b*10 + i]
            angle = np.pi * o_scale * fused_feature
            qml.RZ(phi=angle, wires=[i])
            qml.RX(phi=angle, wires=[i])

        if self.noise_mitigation:
            self._apply_noise_mitigation()

    def _apply_noise_mitigation(self) -> None:
        """
        Apply a linear noise mitigation operator M_noise to enhance robustness against quantum errors.

        Here, the mitigation is implemented as a phase shift (BFT strategy) with a threshold parameter d 
        calibrated as a linear function of the total number of qubits.
        """
        for i in range(self.n_qubits):
            qml.PhaseShift(phi=self.threshold, wires=[i])
