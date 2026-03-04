import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class CyclicMultiLayerRotationalMappingFeatureMap(BaseFeatureMap):
    """
    Cyclic Multi-Layer Rotational Mapping with Global Entanglement feature map class.

    This feature map partitions an 80-dimensional input vector into 10 groups of 8 features each.
    In each layer, a cyclic permutation reassigns these feature groups to qubits such that for layer l, qubit j
    receives the feature group indexed by (j + l) mod n_qubits. Each qubit then undergoes three sequential
    rotations (RZ, RX, and RY) with rotation angles computed as π times a weighted linear combination of a
    selected feature and the overall average of that group. This combination ensures that while one feature
    predominantly controls the rotation, the remaining features in the group are also non-trainably preserved.
    After the rotation layer, a global all-to-all entanglement is applied using controlled-Z (CZ) gates, 
    interconnecting every pair of qubits to capture inter-feature correlations.

    Over multiple layers, the cyclic feature reassignment ensures that each qubit encodes a complete and 
    balanced subset of the full input feature information.
    """

    def __init__(
        self,
        n_qubits: int = 10,
        reps: int = 3,
        normalize: bool = True
    ) -> None:
        """
        Initialize the Cyclic Multi-Layer Rotational Mapping feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers (repetitions). Defaults to 3.
            normalize (bool, optional): Whether to scale input features from [0, 1] to [-1, 1]. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.normalize: bool = normalize

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the cyclic multi-layer rotational mapping with global entanglement.

        The input 80-dimensional vector is partitioned into 10 groups of 8 features. For each layer l and qubit j,
        a cyclic permutation assigns the feature group index as (j + l) mod n_qubits. Each qubit then undergoes three
        rotations: RZ, RX, and RY, with angles computed as π multiplied by a weighted combination of a selected
        feature value and the arithmetic mean of the entire feature group. Following the rotation operations, an
        all-to-all controlled-Z entanglement connects every pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}")

        # Optionally normalize the input from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Loop over the encoding layers
        for l in range(self.reps):
            # Local rotational mapping for each qubit
            for j in range(self.n_qubits):
                # Determine the feature group using the cyclic permutation: sigma_l(j) = (j + l) mod n_qubits
                group_index = (j + l) % self.n_qubits
                start_idx = group_index * 8
                end_idx = start_idx + 8
                group_features = x_proc[start_idx:end_idx]

                # Compute the arithmetic mean of the group to aggregate excess features
                group_mean = np.mean(group_features)

                # Compute rotation angles using a weighted linear combination:
                # For this design, each rotation uses 50% of a selected feature value and 50% of the group mean.
                angle_rz = np.pi * (0.5 * group_features[0] + 0.5 * group_mean)
                angle_rx = np.pi * (0.5 * group_features[1] + 0.5 * group_mean)
                angle_ry = np.pi * (0.5 * group_features[2] + 0.5 * group_mean)

                # Apply the rotations on qubit j
                qml.RZ(phi=angle_rz, wires=j)
                qml.RX(phi=angle_rx, wires=j)
                qml.RY(phi=angle_ry, wires=j)

            # Global entanglement: apply controlled-Z between every pair of qubits
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
