import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Stage Local Re-uploading with Covariance-Optimized Global Connection feature map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 sequential groups of 10 features each.
    For each group (l = 1,...,8), it applies a dual-stage encoding:
      - A local encoding stage (U_local^(l)) that applies R_Z and R_X rotations with angles computed as π * s_l * x,
        followed by a circular (ring-shaped) local entanglement using ControlledPhaseShift gates.
      - A re-uploading stage (U_reupload^(l)) that again applies R_Z and R_X rotations using π * r_l * x on the same features.
    After processing the first four groups (l = 1 to 4), a sparse global entanglement block (U_sparse^(global))
    is inserted. This block employs fixed qubit pairings (determined offline via covariance analysis) using CNOT gates
    to capture long-range inter-feature correlations. The remaining four groups (l = 5 to 8) are then processed similarly.

    The scaling factors s_l and r_l are fixed PCA-derived parameters for the local encoding and re-uploading stages, respectively.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: List[float] = None,
        reupload_scaling: List[float] = None,
        sparse_pairs: List[Tuple[int, int]] = None,
        local_ent_angle: float = np.pi / 4,
    ) -> None:
        """
        Initialize the Dual-Stage Local Re-uploading with Covariance-Optimized Global Connection feature map.

        Args:
            n_qubits (int): Number of qubits. Expected to be 10 for an 80-dimensional input split into 8 groups.
            local_scaling (List[float], optional): Scaling factors for the 8 local encoding layers. Defaults to ones.
            reupload_scaling (List[float], optional): Scaling factors for the 8 re-uploading layers. Defaults to ones.
            sparse_pairs (List[Tuple[int, int]], optional): Fixed qubit pairings for the sparse global entanglement block.
                Defaults to [(0, 5), (1, 6), (2, 7), (3, 8)].
            local_ent_angle (float, optional): Phase angle for the circular CPHASE gate in local entanglement. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Validate and set local scaling factors (expecting 8 values for 8 groups)
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Validate and set re-upload scaling factors (expecting 8 values for 8 groups)
        if reupload_scaling is None:
            self.reupload_scaling = np.ones(8)
        else:
            if len(reupload_scaling) != 8:
                raise ValueError("reupload_scaling must be a list of 8 floats.")
            self.reupload_scaling = np.array(reupload_scaling)

        # Set fixed qubit pairings for the global sparse entanglement block
        if sparse_pairs is None:
            self.sparse_pairs: List[Tuple[int, int]] = [(0, 5), (1, 6), (2, 7), (3, 8)]
        else:
            self.sparse_pairs = sparse_pairs

        self.local_ent_angle: float = local_ent_angle

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dual-Stage Local Re-uploading with Covariance-Optimized Global Connection feature map.

        The 80-dimensional input x is divided into 8 groups of 10 features each. For each group l, the circuit applies:
          - U_local^(l): R_Z and R_X rotations with angles π * s_l * x on the group's features, followed by a circular CPHASE entanglement.
          - U_reupload^(l): A re-uploading layer with R_Z and R_X rotations with angles π * r_l * x on the same group features.
        A sparse global entanglement block using fixed qubit pairings is inserted between the first four and the last four groups.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 8 * self.n_qubits:
            raise ValueError(f"Input feature vector must have {8 * self.n_qubits} features, got {x.shape[0]}.")

        # Process first 4 groups (layers 1 to 4)
        for group in range(0, 4):
            self._apply_local_layer(group, x)

        # Apply sparse global entanglement block
        self._apply_sparse_entanglement()

        # Process remaining 4 groups (layers 5 to 8)
        for group in range(4, 8):
            self._apply_local_layer(group, x)

    def _apply_local_layer(self, group: int, x: np.ndarray) -> None:
        """
        Apply the local encoding and re-uploading for a given group.

        For group l, this applies:
          - Local encoding: R_Z and R_X rotations with scaling factor s_l on features x[10*l:10*(l+1)].
          - Circular (ring-shaped) local entanglement using ControlledPhaseShift gates.
          - Local re-uploading: Additional R_Z and R_X rotations with scaling factor r_l on the same group features.

        Args:
            group (int): Group index (0 to 7).
            x (np.ndarray): Input feature vector of shape (80,).
        """
        start_idx = group * self.n_qubits
        end_idx = start_idx + self.n_qubits

        # Local encoding: apply R_Z and R_X rotations with local scaling factor
        for qubit in range(self.n_qubits):
            angle_local = np.pi * self.local_scaling[group] * x[start_idx + qubit]
            qml.RZ(phi=angle_local, wires=[qubit])
            qml.RX(phi=angle_local, wires=[qubit])

        # Apply circular local entanglement via a ring of ControlledPhaseShift gates
        self._apply_local_entanglement()

        # Local re-uploading: re-apply rotations with re-upload scaling factor
        for qubit in range(self.n_qubits):
            angle_reupload = np.pi * self.reupload_scaling[group] * x[start_idx + qubit]
            qml.RZ(phi=angle_reupload, wires=[qubit])
            qml.RX(phi=angle_reupload, wires=[qubit])

    def _apply_local_entanglement(self) -> None:
        """
        Apply a circular (ring-shaped) ControlledPhaseShift entanglement among qubits.

        Each qubit is entangled with its neighbor in a ring topology.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.local_ent_angle, wires=[qubit, target])

    def _apply_sparse_entanglement(self) -> None:
        """
        Apply the sparse global entanglement block using fixed qubit pairings.

        Uses CNOT gates on predetermined qubit pairs (sparse_pairs) to capture long-range inter-feature correlations.
        """
        for control, target in self.sparse_pairs:
            qml.CNOT(wires=[control, target])
