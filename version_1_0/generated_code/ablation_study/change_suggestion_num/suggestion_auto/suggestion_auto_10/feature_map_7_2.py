import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Uniform Standardized Rotation with Pre-Entanglement Permutation Map

    This feature map encodes an 80-dimensional input by dividing it into groups, where each group
    contains a number of features equal to the number of qubits (80 is assumed to be divisible by n_qubits).
    For each layer corresponding to a group:
      1. A fixed sequence of single-qubit rotations is applied in the order: RX, RZ, RY.
         The rotation angles are computed as fixed linear functions of the input features scaled by
         predetermined factors a, b, and c respectively.
      2. An extra RX rotation is applied on each qubit with a rotation angle computed as d times the
         normalized sum (average) of three selected features from the group. These three features are
         chosen via offline statistical analysis to capture significant inter-feature correlations.
      3. A cyclic permutation operator is applied immediately before the entanglement stage.
      4. The entanglement stage is realized by a standardized block that merges a ring of CNOT gates (for
         nearest-neighbor connectivity) with a staggered diagonal pattern, thereby promoting both local and
         global entanglement.

    All scaling factors (a, b, c, d) are fixed and pre-calibrated offline to ensure optimal gate operations.
    """

    def __init__(self, 
                 n_qubits: int, 
                 a: float = np.pi/4, 
                 b: float = np.pi/4, 
                 c: float = np.pi/4, 
                 d: float = np.pi/4, 
                 extra_indices_rx: Optional[List[int]] = None) -> None:
        """
        Initialize the Uniform Standardized Rotation with Pre-Entanglement Permutation Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits must evenly divide 80.
            a (float): Scaling factor for the RX rotation on individual features.
            b (float): Scaling factor for the RZ rotation on individual features.
            c (float): Scaling factor for the RY rotation on individual features.
            d (float): Scaling factor for the extra RX rotation based on the normalized sum of selected features.
            extra_indices_rx (List[int], optional): Indices (0-indexed within each group) of the three features
                                                     used for computing the extra RX rotation angle.
                                                     Defaults to [0, 1, 2].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Ensure that the number of qubits evenly divides 80.
        if 80 % n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 (e.g., 10 qubits for 80 features).")
        self.num_layers: int = 80 // n_qubits  # Number of layers/groups

        self.a: float = a
        self.b: float = b
        self.c: float = c
        self.d: float = d
        # Default selection indices within each group for the extra RX rotation
        self.extra_indices_rx: List[int] = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]

    def apply_cyclic_permutation(self) -> None:
        """
        Apply a cyclic permutation over the qubits using a chain of SWAP gates.
        This operation shifts the state of each qubit to its neighbor, enhancing mixing prior to entanglement.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def entanglement_block(self) -> None:
        """
        Apply the entanglement block combining a ring of nearest-neighbor CNOT gates with a staggered diagonal pattern.

        The block creates:
          - A ring of CNOT gates connecting each qubit to its neighbor,
          - A closing CNOT from the last qubit to the first,
          - A diagonal connectivity pattern by connecting qubits from the first half to the corresponding qubits
            in the second half of the register.
        """
        # Ring of nearest-neighbor CNOT gates
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Diagonal (staggered) connectivity
        half = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Standardized Rotation with Pre-Entanglement Permutation Map.

        The 80-dimensional input vector is divided into groups of features, each of size equal to the number of qubits.
        For each group (layer):
          1. Apply a fixed sequence of single-qubit rotations (RX, RZ, RY) on each qubit using angles computed as
             linear functions of the corresponding feature and scaled by factors a, b, and c.
          2. Compute a normalized sum (average) of three selected features from the group and apply an extra RX rotation
             on each qubit with the angle given by d times this normalized sum.
          3. Apply a cyclic permutation operator to shuffle the qubit states.
          4. Apply an entanglement block consisting of a ring of CNOT gates and a staggered diagonal connectivity pattern.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features = self.num_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input dimension must be {total_features}.")

        # Process each layer/group
        for layer in range(self.num_layers):
            group_start = layer * self.n_qubits

            # Apply the fixed sequence of single-qubit rotations on each qubit in the group
            for qubit in range(self.n_qubits):
                feature_value = x[group_start + qubit]
                qml.RX(phi=self.a * feature_value, wires=[qubit])
                qml.RZ(phi=self.b * feature_value, wires=[qubit])
                qml.RY(phi=self.c * feature_value, wires=[qubit])

            # Compute the normalized sum (average) of selected features for the extra RX rotation
            extra_sum = sum(x[group_start + idx] for idx in self.extra_indices_rx)
            normalized_sum = extra_sum / float(len(self.extra_indices_rx))
            extra_rx_angle = self.d * normalized_sum

            # Apply the extra RX rotation on each qubit using the normalized feature sum
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_rx_angle, wires=[qubit])

            # Apply the cyclic permutation operator before the entanglement block
            self.apply_cyclic_permutation()

            # Apply the entanglement block (ring of CNOT gates with diagonal connectivity)
            self.entanglement_block()
