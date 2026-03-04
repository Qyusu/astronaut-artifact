import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedRotatingPairingRYFeatureMap(BaseFeatureMap):
    """
    Permutation-Enhanced Rotating Pairing RY Feature Map.

    This feature map encodes 80 normalized PCA features into 8 sequential layers of 10-qubit operations.
    Each layer performs the following steps:
      1. Local embedding: Each qubit is encoded via an RY rotation with angle equal to π times its corresponding feature value.
      2. Cyclic entanglement: CZ gates are applied between each qubit and its neighbor in a ring (periodic boundary conditions).
      3. Permutation stage (Pₗ): A fixed permutation reorders the qubits according to a block-circulant (interleaving) pattern. 
         Here, the intended reordering is from the initial order [0,1,...,9] to [0,5,1,6,2,7,3,8,4,9].
      4. Rotating pairing entanglement (Sₗ): A layer-dependent cross-group entanglement is applied. The 10 qubits are
         split into two disjoint groups (first half: [0,1,2,3,4] and second half: [5,6,7,8,9]). For layer l, the second
         group is cyclically rotated by (l mod 5) positions and then paired with the first group. A CZ gate is applied
         to each pair.

    The overall unitary for input x is given by:
    U(x) = ∏ₗ₌₀⁷ [ (⊗ᵢ₌₁¹⁰ R_Y(π·x₁₀ₗ₊ᵢ)) · (∏ᵢ₌₁¹⁰ CZ_{i, (i+1 mod 10)}) · Pₗ · (∏_{(j,k)∈Sₗ} CZ_{j,k}) ]

    Args:
        n_qubits (int): Number of qubits. Although the design is general, the circuit is executed on a 10-qubit simulator.
        reps (int, optional): Number of layers. Default is 8.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Permutation-Enhanced Rotating Pairing RY Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            reps (int, optional): Number of layers. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Permutation-Enhanced Rotating Pairing RY Feature Map.

        The circuit is constructed in 8 layers. In each layer:
          1. Apply individual RY rotations on each qubit with angles π*x for the corresponding feature.
          2. Entangle adjacent qubits in a cyclic (ring) topology with CZ gates.
          3. Apply a fixed permutation Pₗ via a sequence of SWAP gates to reorder the qubits in a block-circulant manner.
          4. Apply layer-specific cross-group entanglement with CZ gates according to a rotating pairing set Sₗ.

        The input x must be a numpy array of shape (reps * n_qubits, ), i.e., (80,) for 10 qubits and 8 layers.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_length = self.reps * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Expected input length {expected_length}, but got {len(x)}.")

        # Define the fixed permutation P that reorders qubits from [0,1,...,9] to [0,5,1,6,2,7,3,8,4,9]
        # This permutation is implemented via a series of SWAP gates.
        def apply_fixed_permutation() -> None:
            # Swap qubit 1 and qubit 5
            qml.SWAP(wires=[1, 5])
            # Swap qubit 2 and qubit 5
            qml.SWAP(wires=[2, 5])
            # Swap qubit 3 and qubit 6
            qml.SWAP(wires=[3, 6])
            # Swap qubit 4 and qubit 5
            qml.SWAP(wires=[4, 5])
            # Swap qubit 5 and qubit 7
            qml.SWAP(wires=[5, 7])
            # Swap qubit 7 and qubit 8
            qml.SWAP(wires=[7, 8])

        # For cross-group entanglement stage Sₗ, split qubits into two groups:
        first_half = [0, 1, 2, 3, 4]
        second_half = [5, 6, 7, 8, 9]

        # Iterate over each layer
        for layer in range(self.reps):
            # 1. Local embedding: Apply RY rotations using features for this layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = np.pi * float(x[feature_index])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Cyclic entanglement: Apply CZ between each qubit and its neighbor in a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Permutation Stage: Apply fixed permutation Pₗ via SWAP network
            apply_fixed_permutation()

            # 4. Cross-group entanglement: Apply layer-specific rotating pairing CZ gates
            # Rotate the second half by an offset determined by the current layer
            offset = layer % len(second_half)  # offset cycles over 0,...,4
            # Create rotated version of second_half
            rotated_second_half = second_half[offset:] + second_half[:offset]
            # Apply CZ gates between corresponding qubits in first_half and rotated second_half
            for idx in range(len(first_half)):
                qml.CZ(wires=[first_half[idx], rotated_second_half[idx]])
