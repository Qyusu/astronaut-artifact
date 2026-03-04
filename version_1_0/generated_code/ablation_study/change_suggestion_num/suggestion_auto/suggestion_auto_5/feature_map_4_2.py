import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StreamlinedRotatingCrossGroupRYFeatureMap(BaseFeatureMap):
    """
    Streamlined Rotating Cross-Group RY Feature Map.

    This feature map encodes 80 normalized PCA features into 8 sequential layers on a 10-qubit system.
    Each layer consists of the following steps:
      1. Local encoding: Each qubit receives an RY rotation with an angle of π multiplied by its corresponding feature value.
      2. Cyclic entanglement: CZ gates are applied between neighboring qubits in a closed loop, i.e., qubit i is entangled with qubit (i+1) mod 10.
      3. Additional cross-group entanglement (applied only on odd-indexed layers):
         The qubits are divided into two groups of equal size. A predetermined pairing set Tₗ is constructed by
         cyclically rotating the second group relative to the first. For example, starting with T₀ = {(0,5), (1,6), (2,7), (3,8), (4,9)},
         subsequent odd layers apply a rotation shift to these pairings.

    The overall unitary for input x is given by:
    U(x) = ∏ₗ₌₀⁷ [ (⊗ᵢ₌₁¹⁰ R_Y(π·x₁₀l+ᵢ)) · (∏ᵢ₌₁¹⁰ CZ_{i, (i+1 mod 10)}) · (δ_{l mod 2,1} · ∏_{(j,k)∈Tₗ} CZ_{j,k}) ],
    where δ_{l mod 2,1} ensures that the additional cross-group entanglement is only applied on odd-indexed layers.

    Args:
        n_qubits (int): Number of qubits. Although the design is general, this circuit is intended for a 10-qubit simulator.
        reps (int, optional): Number of layers. Default is 8.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Streamlined Rotating Cross-Group RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the target simulator).
            reps (int, optional): Number of layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Rotating Cross-Group RY Feature Map.

        The input x is a NumPy array of shape (reps * n_qubits,), i.e., (80,) for a 10-qubit system with 8 layers.

        In each layer:
          1. Apply RY rotations on each qubit with angle π*x corresponding to each feature.
          2. Create cyclic entanglement by applying CZ gates between adjacent qubits in a cyclic (ring) topology.
          3. On odd-indexed layers (l mod 2 == 1), perform an additional cross-group entanglement stage. Here,
             the qubits are split into two groups. The second group is cyclically rotated by an offset (determined by l),
             and a CZ gate is applied between each corresponding pair from the first group and the rotated second group.

        Args:
            x (np.ndarray): Input feature vector of shape (reps * n_qubits,).
        """
        expected_length = self.reps * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Expected input vector of length {expected_length}, but got {len(x)}")

        for layer in range(self.reps):
            # 1. Local encoding: Apply RY rotations with angles π * x for each qubit in this layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = np.pi * float(x[feature_index])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Cyclic entanglement: Apply CZ between each qubit and its neighbor in a cyclic manner
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Additional cross-group entanglement on odd-indexed layers
            if layer % 2 == 1:
                # Divide qubits into two groups (first half and second half)
                group_size = self.n_qubits // 2
                first_half = list(range(0, group_size))
                second_half = list(range(group_size, self.n_qubits))

                # Determine the cyclic rotation offset for the second group based on the current layer index
                offset = layer % group_size  # offset ranges from 0 to group_size-1
                rotated_second_half = second_half[offset:] + second_half[:offset]

                # Apply CZ gates for the predetermined set Tₗ between corresponding qubits
                for idx in range(group_size):
                    qml.CZ(wires=[first_half[idx], rotated_second_half[idx]])
