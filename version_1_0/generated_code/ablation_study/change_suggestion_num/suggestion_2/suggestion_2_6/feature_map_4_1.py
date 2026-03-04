import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """
    Covariance-Guided Sparse Global with Interleaved Re-uploading feature map.

    This feature map divides an 80-dimensional PCA-reduced input into eight groups of 10 features.
    Each group is encoded by sequentially applying R_Z and R_X rotations, where each rotation angle is
    computed as π multiplied by the corresponding feature value and a group-specific scaling factor.
    Intra-group feature interactions are captured with a ring of CNOT gates.

    After groups 1–3, a sparse global entanglement stage (U_sparse^(1)) is applied using a predetermined
    set of qubit pairings (derived offline via covariance analysis). Immediately afterward, a re-uploading
    layer (U_reupload^(1)) is applied, which re-encodes qubit rotations using the first group's features
    and a distinct re-upload scaling factor.

    Groups 4–6 are then processed similarly, followed by a second sparse global entanglement stage (U_sparse^(2))
    and a second re-uploading layer (U_reupload^(2)). Finally, groups 7–8 are encoded to complete the circuit.

    The hyperparameters local_scaling and reupload_scaling are lists of scaling factors for the local encoding
    and the re-uploading layers, respectively. sparse_pairs1 and sparse_pairs2 are the predetermined qubit
    pairs used during the two sparse entanglement stages.
    
    Note: For a 10-qubit system, the 80 input features are partitioned into 8 groups of 10 features each.
    """

    def __init__(
        self,
        n_qubits: int,
        local_scaling: List[float] = None,
        reupload_scaling: List[float] = None,
        sparse_pairs1: List[Tuple[int, int]] = None,
        sparse_pairs2: List[Tuple[int, int]] = None,
    ) -> None:
        """
        Initialize the Covariance-Guided Sparse Global with Interleaved Re-uploading feature map.

        Args:
            n_qubits (int): Number of qubits. With an 80-dimensional input, 8 * n_qubits features are expected.
            local_scaling (List[float], optional): Scaling factors for each of the 8 local encoding layers.
                Defaults to ones if not provided.
            reupload_scaling (List[float], optional): Scaling factors for the 2 re-uploading layers. Defaults to [1.0, 1.0].
            sparse_pairs1 (List[Tuple[int, int]], optional): Qubit pairings for the first sparse global entanglement stage.
                Defaults to [(0, 5), (2, 7), (4, 9)] if not provided.
            sparse_pairs2 (List[Tuple[int, int]], optional): Qubit pairings for the second sparse global entanglement stage.
                Defaults to [(1, 6), (3, 8)] if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Ensure there are 8 scaling factors for the 8 groups
        if local_scaling is None:
            self.local_scaling = np.ones(8)
        else:
            if len(local_scaling) != 8:
                raise ValueError("local_scaling must be a list of 8 floats.")
            self.local_scaling = np.array(local_scaling)

        # Ensure there are 2 re-upload scaling factors
        if reupload_scaling is None:
            self.reupload_scaling = np.array([1.0, 1.0])
        else:
            if len(reupload_scaling) != 2:
                raise ValueError("reupload_scaling must be a list of 2 floats.")
            self.reupload_scaling = np.array(reupload_scaling)

        # Set predetermined sparse entanglement pairs if not provided
        if sparse_pairs1 is None:
            self.sparse_pairs1: List[Tuple[int, int]] = [(0, 5), (2, 7), (4, 9)]
        else:
            self.sparse_pairs1 = sparse_pairs1

        if sparse_pairs2 is None:
            self.sparse_pairs2: List[Tuple[int, int]] = [(1, 6), (3, 8)]
        else:
            self.sparse_pairs2 = sparse_pairs2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Covariance-Guided Sparse Global with Interleaved Re-uploading feature map.

        The 80-dimensional input x is divided into 8 groups of 10 features each. For each group, the qubits are
        encoded using R_Z and R_X rotations with angles π * s_l * x, where s_l is the scaling factor for that group.
        After each group encoding, intra-group entanglement is introduced via a ring of CNOT gates.

        Sparse global entanglement stages are inserted after group 3 and group 6 using predetermined qubit
        pairings, and each such stage is immediately followed by a re-uploading layer that re-encodes the
        qubits using the first group of features and a distinct re-upload scaling factor.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input must have 80 features, but got {x.shape[0]}.")

        # Process groups 1 to 3 (groups 0, 1, 2 in 0-index): local encoding with intra-group entanglement
        for group in range(0, 3):
            start_idx = group * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = np.pi * self.local_scaling[group] * x[start_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            self._apply_intra_group_entanglement()

        # First sparse global entanglement stage (after group 3)
        self._apply_sparse_global_entanglement(self.sparse_pairs1)

        # First re-uploading layer: re-encode using the first group of features (indices 0 to n_qubits-1)
        self._apply_reupload_layer(self.reupload_scaling[0], x[0:self.n_qubits])

        # Process groups 4 to 6 (groups 3, 4, 5 in 0-index): local encoding with intra-group entanglement
        for group in range(3, 6):
            start_idx = group * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = np.pi * self.local_scaling[group] * x[start_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            self._apply_intra_group_entanglement()

        # Second sparse global entanglement stage (after group 6)
        self._apply_sparse_global_entanglement(self.sparse_pairs2)

        # Second re-uploading layer: again re-encode using the first group of features
        self._apply_reupload_layer(self.reupload_scaling[1], x[0:self.n_qubits])

        # Process groups 7 and 8 (groups 6 and 7 in 0-index): local encoding with intra-group entanglement
        for group in range(6, 8):
            start_idx = group * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = np.pi * self.local_scaling[group] * x[start_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            self._apply_intra_group_entanglement()

    def _apply_intra_group_entanglement(self) -> None:
        """
        Apply intra-group entanglement using a ring of CNOT gates.

        Each qubit is entangled with its neighbor in a circular topology.
        """
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

    def _apply_sparse_global_entanglement(self, pairs: List[Tuple[int, int]]) -> None:
        """
        Apply a sparse global entanglement stage using predetermined qubit pairings.

        Args:
            pairs (List[Tuple[int, int]]): List of qubit pairs for CNOT entanglement.
        """
        for control, target in pairs:
            qml.CNOT(wires=[control, target])

    def _apply_reupload_layer(self, reupload_factor: float, features: np.ndarray) -> None:
        """
        Apply a re-uploading layer by re-encoding the qubits using R_Z and R_X rotations based on input features.

        Args:
            reupload_factor (float): Scaling factor for the re-uploading layer.
            features (np.ndarray): A vector of features (expected length equal to number of qubits) used for re-encoding.
        """
        for qubit in range(self.n_qubits):
            angle = np.pi * reupload_factor * features[qubit]
            qml.RZ(phi=angle, wires=[qubit])
            qml.RX(phi=angle, wires=[qubit])
