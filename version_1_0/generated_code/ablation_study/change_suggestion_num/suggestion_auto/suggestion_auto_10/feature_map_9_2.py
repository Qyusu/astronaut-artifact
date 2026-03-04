import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Partial-Entanglement Permutation Map with Moderated Extra RX Feature Map

    This feature map encodes an 80-dimensional input by dividing it into 8 layers (groups) of 10 features each.
    In each layer, a dynamic rotation sequence is applied on every qubit following a permutation of the operations
    RX, RZ, and RY. The rotation angles are linear functions of the input features scaled by parameters \(\alpha^{(l)}\),
    \(\beta^{(l)}\), and \(\gamma^{(l)}\) which are tightly recalibrated in-situ. An extra RX rotation is applied next,
    with its angle computed as the sum of three pre-selected features multiplied by a reduced scaling parameter \(\delta^{(l)}\).
    Subsequently, a partial entanglement block (group-based CNOT operations) is executed, followed by a cyclic
    permutation (implemented with SWAP gates) to mix qubit assignments, and finally a global ring-plus-diagonal entanglement
    block is applied to secure robust connectivity.

    Note: n_qubits must evenly divide 80 (e.g., 10 qubits for 80 features).
    """

    def __init__(
        self,
        n_qubits: int,
        alpha_list: Optional[List[float]] = None,
        beta_list: Optional[List[float]] = None,
        gamma_list: Optional[List[float]] = None,
        delta_list: Optional[List[float]] = None,
        extra_indices_rx: Optional[List[int]] = None
    ) -> None:
        """
        Initialize the Partial-Entanglement Permutation Map with Moderated Extra RX feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (e.g., 10 qubits for 80 features).
            alpha_list (List[float], optional): Scaling factors for the first rotation in each layer.
                Defaults to [pi/4] * num_layers.
            beta_list (List[float], optional): Scaling factors for the second rotation in each layer.
                Defaults to [pi/4] * num_layers.
            gamma_list (List[float], optional): Scaling factors for the third rotation in each layer.
                Defaults to [pi/4] * num_layers.
            delta_list (List[float], optional): Scaling factors for the extra RX rotation in each layer.
                Defaults to [pi/16] * num_layers.
            extra_indices_rx (List[int], optional): Indices (within each group) used to compute the extra RX angle.
                Defaults to [0, 1, 2].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 (e.g., 10 qubits for 80 features).")
        self.num_layers = 80 // n_qubits

        default_alpha = np.pi / 4
        default_beta = np.pi / 4
        default_gamma = np.pi / 4
        default_delta = np.pi / 16

        self.alpha_list = alpha_list if alpha_list is not None else [default_alpha] * self.num_layers
        self.beta_list = beta_list if beta_list is not None else [default_beta] * self.num_layers
        self.gamma_list = gamma_list if gamma_list is not None else [default_gamma] * self.num_layers
        self.delta_list = delta_list if delta_list is not None else [default_delta] * self.num_layers

        self.extra_indices_rx = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]
        for idx in self.extra_indices_rx:
            if idx < 0 or idx >= self.n_qubits:
                raise ValueError(f"Each index in extra_indices_rx must be between 0 and {self.n_qubits - 1}.")

    def apply_pre_entanglement_permutation(self) -> None:
        """Apply a cyclic permutation on the qubits using SWAP gates to mix qubit assignments."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def group_entanglement_block(self) -> None:
        """Apply a partial (group-based) entanglement block by entangling qubits within defined subgroups."""
        if self.n_qubits % 2 == 0:
            group_size = self.n_qubits // 2
            groups = [list(range(0, group_size)), list(range(group_size, self.n_qubits))]
        else:
            groups = [list(range(self.n_qubits))]

        for group in groups:
            # Apply ring entanglement within the group
            for i in range(len(group) - 1):
                qml.CNOT(wires=[group[i], group[i + 1]])
            # Close the ring
            qml.CNOT(wires=[group[-1], group[0]])

    def global_entanglement_block(self) -> None:
        """Apply a global ring-plus-diagonal entanglement block using CNOT gates for full connectivity."""
        # Ring entanglement over all qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Diagonal connectivity for even number of qubits
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Partial-Entanglement Permutation Map with Moderated Extra RX feature map.

        The 80-dimensional input vector is divided into 8 layers (groups) of 10 features each. For each layer:
          1. A dynamic rotation sequence is applied to each qubit in a permuted order using rotations (RX, RZ, RY),
             with scaling factors \(\alpha^{(l)}\), \(\beta^{(l)}\), and \(\gamma^{(l)}\) respectively.
          2. A moderated extra RX rotation is applied uniformly, with its angle computed from the sum of three selected features
             scaled by \(\delta^{(l)}\).
          3. A partial (group-based) entanglement block is executed to entangle qubits within subgroups.
          4. A cyclic permutation operator is then applied to further mix qubit assignments.
          5. Finally, a global ring-plus-diagonal entanglement block is applied to secure robust connectivity.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features = self.num_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input dimension must be {total_features}.")

        # Mapping for rotation gates
        rotation_gate_map = {"RX": qml.RX, "RZ": qml.RZ, "RY": qml.RY}

        for layer in range(self.num_layers):
            group_start = layer * self.n_qubits

            # Determine the dynamic rotation order based on the layer index
            if layer % 3 == 0:
                rotation_order = ["RX", "RZ", "RY"]
            elif layer % 3 == 1:
                rotation_order = ["RZ", "RY", "RX"]
            else:
                rotation_order = ["RY", "RX", "RZ"]

            # Scaling factors for the rotations in the order: first uses alpha, then beta, then gamma
            scaling_factors = [self.alpha_list[layer], self.beta_list[layer], self.gamma_list[layer]]

            # Apply the dynamic rotation sequence for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]
                for idx, gate_name in enumerate(rotation_order):
                    rotation_gate_map[gate_name](phi=scaling_factors[idx] * feature_val, wires=[qubit])

            # Compute the moderated extra RX rotation angle from the sum of three selected features
            extra_sum = sum(x[group_start + idx] for idx in self.extra_indices_rx)
            extra_angle = self.delta_list[layer] * extra_sum
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_angle, wires=[qubit])

            # Apply the partial (group-based) entanglement block
            self.group_entanglement_block()

            # Apply the cyclic permutation operator to mix qubit assignments
            self.apply_pre_entanglement_permutation()

            # Apply the global ring-plus-diagonal entanglement block for robust connectivity
            self.global_entanglement_block()
