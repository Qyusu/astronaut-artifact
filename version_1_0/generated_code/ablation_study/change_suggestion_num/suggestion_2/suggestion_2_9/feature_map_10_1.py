import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RedundantEncodingWithFineTunedPermutedCompositeEntanglementFeatureMap(BaseFeatureMap):
    """
    Redundant Encoding with Fine-Tuned Permuted Composite Entanglement Feature Map.

    This feature map partitions the 80-dimensional PCA-reduced input into 10 groups of 8 features, each
    encoded on a dedicated qubit. It applies two successive local encoding blocks, each consisting of
    alternating RZ and RY rotations. The rotation angles are determined by the formula:

      angle = (alpha * π + beta * δ_{ij}) * x_feature,

    where δ_{ij} = (x_feature * (1 - x_feature)) / 0.25, capturing a normalized variance of the feature.

    Following the local rotations, a composite entanglement stage is applied:
      1. U_ring: A standard cyclic ring entanglement layer using CNOT gates between adjacent qubits.
      2. U_perm: A finely tuned permutation operator implemented via a fixed sequence of SWAP gates
         to reorder qubits and foster non-adjacent interactions.
      3. U_ring^(rev): A reversed cyclic ring entanglement layer using CNOT gates on the reversed qubit order.

    Note:
      - The design employs fixed (non-trainable) parameters alpha and beta for rotation scaling.
      - The local encoding block is applied twice (redundant encoding) to reinforce local signal fidelity.
    """
    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 0.5) -> None:
        """Initialize the feature map with fixed rotation scaling parameters.

        Args:
            n_qubits (int): Number of qubits. For this feature map, it is expected to be 10.
            alpha (float, optional): Constant multiplier for the π term in the rotation angle. Defaults to 1.0.
            beta (float, optional): Constant multiplier for the variance term in the rotation angle. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for Redundant Encoding with Fine-Tuned Permuted Composite Entanglement.

        The circuit comprises the following stages:
          1. Redundant Local Encoding:
             - The 80 features are partitioned into 10 groups of 8 features each.
             - Two successive blocks (redundant encoding) are applied on each qubit.
             - For each feature x in a group, the rotation angle is computed as:
                   angle = (alpha * π + beta * δ_{ij}) * x
               with δ_{ij} = (x * (1 - x)) / 0.25.
             - Alternating RZ and RY rotations are applied on the corresponding qubit.

          2. Composite Entanglement Stage:
             a. U_ring: Standard cyclic ring entanglement using CNOT gates on adjacent qubits.
             b. U_perm: A fixed permutation operator implemented via SWAP gates to reorder qubits.
             c. U_ring^(rev): Reversed cyclic ring entanglement using CNOT gates on the reversed qubit order.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Expected input vector of length 80, got {x.shape[0]}.")

        # Ensure that the features can be evenly divided among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) does not evenly divide 80 features.")

        group_size: int = 80 // self.n_qubits

        # 1. Redundant Local Encoding: Apply two successive blocks of rotations per qubit
        for rep in range(2):
            for i in range(self.n_qubits):
                # Extract features for qubit i
                group_features = x[i * group_size : (i + 1) * group_size]
                for feature in group_features:
                    # Compute normalized variance measure for the feature
                    delta: float = (feature * (1 - feature)) / 0.25
                    angle: float = (self.alpha * np.pi + self.beta * delta) * feature
                    # Apply alternating RZ and RY rotations
                    qml.RZ(phi=angle, wires=[i])
                    qml.RY(phi=angle, wires=[i])

        # 2. Composite Entanglement Stage
        # 2a. U_ring: Standard cyclic ring entanglement layer using CNOT gates
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])

        # 2b. U_perm: Finely tuned permutation operator implemented via SWAP gates
        # The following sequence of SWAP gates reorders the qubits to foster non-adjacent interactions
        qml.SWAP(wires=[1, 5])
        qml.SWAP(wires=[2, 8])
        qml.SWAP(wires=[3, 7])
        qml.SWAP(wires=[4, 9])

        # 2c. U_ring^(rev): Reversed cyclic ring entanglement layer using CNOT gates
        reversed_order = list(reversed(range(self.n_qubits)))
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.CNOT(wires=[reversed_order[i], reversed_order[next_qubit]])
