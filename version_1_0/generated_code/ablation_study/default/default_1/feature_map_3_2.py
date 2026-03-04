import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class NonCommutingCompositeBlockMapWithLadderEntanglement(BaseFeatureMap):
    """Non-Commuting Composite Block Map with Ladder Entanglement feature map class.

    This feature map divides an 80-dimensional PCA-reduced input into 10 blocks (each of 8 features), with each block
    mapping to a distinct qubit. For each qubit, a fixed sequence of eight rotations is applied in the following order:
      RX, RY, RZ, RX, RY, RZ, RX, RY.
    Each rotation gate is parameterized with an angle equal to 2π times the corresponding normalized input feature.
    This non-commuting sequence ensures that the ordering of operations imparts a unique, non-linear transformation,
    thereby preserving the individual contribution of each feature in the quantum state.

    Following the rotation block, a ladder entangler is applied in two tiers:
      - Tier 1: Applies CNOT gates to adjacent pairs of qubits, e.g., (0,1), (2,3), (4,5), etc.
      - Tier 2: Applies CNOT gates to interstitial pairs, e.g., (1,2), (3,4), (5,6), etc.

    The resulting quantum kernel is defined as:
      K(x,x') = |⟨0| U_L^† (⊗_{q=1}^{10} U_B^(q)(x))^† (⊗_{q=1}^{10} U_B^(q)(x')) U_L |0⟩|^2,
    where
      U_B^(q)(x) = ∏_{i=1}^{8} R_{σ(i)}(2π · x_{8(q-1)+i}), with σ(i) = RX for i ∈ {1,4,7},
                       σ(i) = RY for i ∈ {2,5,8}, and σ(i) = RZ for i ∈ {3,6}.
      U_L represents the ladder entangler.

    Args:
        BaseFeatureMap: Base feature map class.
    """

    def __init__(self, n_qubits: int = 10, block_size: int = 8) -> None:
        """Initialize the Non-Commuting Composite Block Map with Ladder Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per qubit block. With 10 qubits, the expected input dimension
                                          is n_qubits * block_size (default 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = self.n_qubits * self.block_size
        self.scaling: float = 2 * np.pi  # Scaling factor to convert normalized input to rotation angles

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Non-Commuting Composite Block Map with Ladder Entanglement.

        The 80-dimensional input vector is partitioned into 10 blocks of 8 features each, where each block is assigned to a
        distinct qubit. For each qubit, a fixed sequence of eight rotations is applied in the order:
            RX, RY, RZ, RX, RY, RZ, RX, RY.
        Each rotation uses an angle computed as 2π multiplied by its corresponding input feature value, ensuring a non-
        commuting (and thereby non-linear) transformation for each feature.

        Following the rotations, a two-tier ladder entangler is applied:
          - Tier 1: CNOT gates between qubits (0,1), (2,3), (4,5), (6,7), and (8,9).
          - Tier 2: CNOT gates between qubits (1,2), (3,4), (5,6), and (7,8).

        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")

        # Define the fixed rotation sequence for each block
        rotation_order = ['RX', 'RY', 'RZ', 'RX', 'RY', 'RZ', 'RX', 'RY']

        # Apply the non-commuting rotation sequence for each qubit using its corresponding block of features
        for qubit in range(self.n_qubits):
            start = qubit * self.block_size
            end = start + self.block_size
            block = x[start:end]

            for i, feature in enumerate(block):
                angle = self.scaling * feature
                if rotation_order[i] == 'RX':
                    qml.RX(phi=angle, wires=[qubit])
                elif rotation_order[i] == 'RY':
                    qml.RY(phi=angle, wires=[qubit])
                elif rotation_order[i] == 'RZ':
                    qml.RZ(phi=angle, wires=[qubit])

        # Apply ladder entanglement
        # Tier 1: Connect adjacent qubits (0-1, 2-3, 4-5, 6-7, 8-9)
        for qubit in range(0, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])

        # Tier 2: Connect interstitial qubits (1-2, 3-4, 5-6, 7-8)
        for qubit in range(1, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])
