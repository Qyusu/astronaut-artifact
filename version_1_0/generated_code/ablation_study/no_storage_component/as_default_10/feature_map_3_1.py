import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DirectMultiRotationAllToAllQuantumFeatureMap(BaseFeatureMap):
    """
    Direct Multi-Rotation All-to-All Quantum Feature Map.

    This feature map divides an 80-dimensional input vector into 10 groups of 8 features, each group assigned to one qubit.
    For each qubit, eight sequential rotations are applied in the following order:
      RZ(π·x₁), RX(π·x₂), RZ(π·x₃), RY(π·x₄), RZ(π·x₅), RX(π·x₆), RY(π·x₇), RZ(π·x₈).
    Here, each feature x is assumed to be normalized (e.g., in the [0, 1] range) and then scaled by π.

    To ensure balanced feature encoding across layers, a cyclic permutation is applied to the feature groups in each layer.
    Specifically, in layer l (starting at 0), for qubit j, the feature group is taken as the 8 consecutive features
    starting from index ((j + l) mod 10)*8 in the input vector.

    After the rotations, an all-to-all controlled-phase entanglement layer is applied. In this stage, a ControlledPhaseShift
    gate with a fixed phase (default π/2) is applied between every unique pair of qubits.

    Over L layers, the circuit is constructed as:
      |Φ(x)⟩ = ∏ₗ [ ⨂ⱼ ( RZ(π·x_{σₗ(8j+1)}) RX(π·x_{σₗ(8j+2)}) RZ(π·x_{σₗ(8j+3)}) RY(π·x_{σₗ(8j+4)})
                       RZ(π·x_{σₗ(8j+5)}) RX(π·x_{σₗ(8j+6)}) RY(π·x_{σₗ(8j+7)}) RZ(π·x_{σₗ(8j+8)}) )
                    ⋅ U_CP ] |0¹⁰⟩.

    The cyclic permutation σₗ ensures that over multiple layers, every qubit is influenced by a diverse set of input features,
    reducing positional bias in feature encoding.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi / 2,
                 normalize: bool = False) -> None:
        """
        Initialize the Direct Multi-Rotation All-to-All Quantum Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the controlled-phase (CP) entanglement gates.
                                          Defaults to π/2.
            normalize (bool, optional): If True, normalize input features from [0, 1] to [-1, 1].
                                        By default, inputs are assumed to be pre-normalized in [0, 1].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Direct Multi-Rotation All-to-All Quantum Feature Map.

        The 80-dimensional input vector is divided into 10 groups of 8 features. For each layer l and for each qubit j,
        a cyclic permutation is applied such that qubit j uses the feature group starting at index ((j + l) mod 10) * 8.
        The eight features in the selected group are then used for sequential rotations:
          RZ(π·x₁), RX(π·x₂), RZ(π·x₃), RY(π·x₄), RZ(π·x₅), RX(π·x₆), RY(π·x₇), RZ(π·x₈).
        Following the rotations, an all-to-all controlled-phase entanglement layer is applied by executing a ControlledPhaseShift
        gate between every pair of distinct qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}.")

        # Optionally normalize the input features from [0, 1] to [-1, 1] if requested
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Loop over each encoding layer
        for l in range(self.reps):
            # For each qubit, select the feature group using a cyclic permutation
            for j in range(self.n_qubits):
                # Determine the feature group index via cyclic permutation: (j + l) mod n_qubits
                group_index = (j + l) % self.n_qubits
                start_idx = group_index * 8
                end_idx = start_idx + 8
                group_features = x_proc[start_idx:end_idx]

                # Apply eight sequential rotations on qubit j using the group's features
                qml.RZ(phi=np.pi * group_features[0], wires=j)
                qml.RX(phi=np.pi * group_features[1], wires=j)
                qml.RZ(phi=np.pi * group_features[2], wires=j)
                qml.RY(phi=np.pi * group_features[3], wires=j)
                qml.RZ(phi=np.pi * group_features[4], wires=j)
                qml.RX(phi=np.pi * group_features[5], wires=j)
                qml.RY(phi=np.pi * group_features[6], wires=j)
                qml.RZ(phi=np.pi * group_features[7], wires=j)

            # Apply an all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, j])
