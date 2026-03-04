import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicRotationalOrderPermutationWithAllToAllEntanglementFeatureMap(BaseFeatureMap):
    """
    Cyclic Rotational Order Permutation with All-to-All Entanglement feature map.

    This quantum feature map takes an 80-dimensional input and divides it into 10 groups of 8 features, with each
    group assigned to a distinct qubit. In each encoding layer, two cyclic permutation schemes are applied:
      1. A cyclic permutation of feature groups among the qubits, ensuring that in layer l the feature group used by qubit j
         is given by index (j + l) mod 10.
      2. A cyclic permutation of the fixed sequence of rotation gates. The base rotation order is defined as:
         [RZ, RX, RZ, RY, RZ, RX, RY, RZ]. In layer l, this sequence is cyclically shifted by l positions, so the
         m-th rotation in that layer uses the rotation type given by the permuted order.

    Each rotation is applied with an angle equal to π multiplied by the corresponding (normalized) input feature.
    After applying the rotations to all qubits, an all-to-all controlled-phase entanglement layer is implemented
    using ControlledPhaseShift gates (with a fixed phase, default π/2) between every distinct pair of qubits.

    Over L layers, the overall circuit is constructed as the sequential application of these blocks, thereby
    ensuring both a diversified encoding of features and a robust entanglement across the qubit register.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi / 2,
                 normalize: bool = False) -> None:
        """
        Initialize the Cyclic Rotational Order Permutation with All-to-All Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the controlled-phase entanglement gates (U_CP). Defaults to π/2.
            normalize (bool, optional): If True, normalize input features from [0, 1] to [-1, 1].
                                        If False, inputs are assumed to be already normalized.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Cyclic Rotational Order Permutation with All-to-All Entanglement feature map.

        The 80-dimensional input vector is divided into 10 groups of 8 features. For each layer l (0-indexed) and each qubit j,
        a cyclic permutation is applied to assign the feature group: group_index = (j + l) mod n_qubits.
        Then, a cyclic permutation of the rotation order is applied, where the base order
        [RZ, RX, RZ, RY, RZ, RX, RY, RZ] is shifted by l positions. For each rotation m (0 ≤ m < 8), the corresponding
        rotation gate is applied with angle = π * x_feature, where x_feature is the m-th feature in the selected group.
        After the rotations on all qubits, an all-to-all controlled-phase entanglement layer is added by applying a
        ControlledPhaseShift gate between every unique pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}.")

        # Optionally normalize input features from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Define the base rotation order
        base_order = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        order_length = len(base_order)

        # Loop over each encoding layer
        for l in range(self.reps):
            # Compute the cyclic permutation of the rotation order for this layer
            shift = l % order_length
            rotation_order = base_order[shift:] + base_order[:shift]
            
            # For each qubit, apply the sequence of rotations with permuted order
            for j in range(self.n_qubits):
                # Determine the feature group for qubit j using cyclic permutation: group_index = (j + l) mod n_qubits
                group_index = (j + l) % self.n_qubits
                start_idx = group_index * 8
                end_idx = start_idx + 8
                group_features = x_proc[start_idx:end_idx]

                # Apply rotations in the permuted order
                for m in range(8):
                    angle = np.pi * group_features[m]
                    rotation_type = rotation_order[m]
                    if rotation_type == "RZ":
                        qml.RZ(phi=angle, wires=j)
                    elif rotation_type == "RX":
                        qml.RX(phi=angle, wires=j)
                    elif rotation_type == "RY":
                        qml.RY(phi=angle, wires=j)
                    else:
                        raise ValueError(f"Unsupported rotation type: {rotation_type}")

            # Apply all-to-all controlled-phase entanglement (U_CP) for the current layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, j])
