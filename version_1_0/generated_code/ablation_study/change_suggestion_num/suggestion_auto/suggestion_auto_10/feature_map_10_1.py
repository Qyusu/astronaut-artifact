import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Permutation with Layer-Specific Rotation and CRX Enhancement Feature Map

    This feature map encodes an 80-dimensional input by partitioning it into 8 layers of 10 features each.
    In each layer, a dynamic rotation schedule is applied on every qubit using one of the six permutations of
    RX, RY, and RZ. Rotation angles are computed as fixed linear functions scaled by layer-specific parameters
    a, b, and c. An extra RX is applied with angle computed from the linear sum of three pre-selected features,
    scaled by parameter d. Then, a cyclic permutation (P1) is applied, followed by a two-qubit CRX gate whose
    angle is derived from the difference between the sums of the first and second halves of the layer's features,
    scaled by a layer-specific parameter. Next, an entanglement block is applied that alternates between a group-based
    structure (even layers) and a fully connected structure (odd layers). A second cyclic permutation (P2) is
    then executed, and finally a global ring-plus-diagonal entanglement block is applied to complete the layer.

    Note: n_qubits must evenly divide 80 (e.g. n_qubits=10 leads to 8 layers).
    """

    def __init__(
        self,
        n_qubits: int,
        a_list: Optional[List[float]] = None,
        b_list: Optional[List[float]] = None,
        c_list: Optional[List[float]] = None,
        d_list: Optional[List[float]] = None,
        crx_list: Optional[List[float]] = None,
        extra_indices_rx: Optional[List[int]] = None
    ) -> None:
        """
        Initialize the Dual-Permutation with Layer-Specific Rotation and CRX Enhancement feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (e.g. 10 qubits for 80 features).
            a_list (List[float], optional): Scaling factors for the first rotation in each layer.
                Defaults to [pi/4] * num_layers.
            b_list (List[float], optional): Scaling factors for the second rotation in each layer.
                Defaults to [pi/4] * num_layers.
            c_list (List[float], optional): Scaling factors for the third rotation in each layer.
                Defaults to [pi/4] * num_layers.
            d_list (List[float], optional): Scaling factors for the extra RX rotation in each layer.
                Defaults to [pi/16] * num_layers.
            crx_list (List[float], optional): Scaling factors for the CRX gate in each layer.
                Defaults to [pi/8] * num_layers.
            extra_indices_rx (List[int], optional): Indices (within each layer) used to compute the extra RX angle.
                Defaults to [0, 1, 2].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 (e.g. 10 qubits for 80 features).")
        self.num_layers = 80 // self.n_qubits

        default_a = np.pi / 4
        default_b = np.pi / 4
        default_c = np.pi / 4
        default_d = np.pi / 16
        default_crx = np.pi / 8

        self.a_list = a_list if a_list is not None else [default_a] * self.num_layers
        self.b_list = b_list if b_list is not None else [default_b] * self.num_layers
        self.c_list = c_list if c_list is not None else [default_c] * self.num_layers
        self.d_list = d_list if d_list is not None else [default_d] * self.num_layers
        self.crx_list = crx_list if crx_list is not None else [default_crx] * self.num_layers

        self.extra_indices_rx = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]
        for idx in self.extra_indices_rx:
            if idx < 0 or idx >= self.n_qubits:
                raise ValueError(f"Each index in extra_indices_rx must be between 0 and {self.n_qubits - 1}.")

    def _cyclic_permutation(self) -> None:
        """Apply a full cyclic permutation of qubits using SWAP gates."""
        # Swap adjacent qubits
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])
        # Complete the cycle by swapping the last and first qubit
        qml.SWAP(wires=[self.n_qubits - 1, 0])

    def _group_entanglement_block(self) -> None:
        """Apply a group-based entanglement block by partitioning qubits into two equal groups and
        entangling qubits in a ring within each group."""
        half = self.n_qubits // 2
        groups = [list(range(0, half)), list(range(half, self.n_qubits))]
        for group in groups:
            # Apply ring entanglement within the group
            for i in range(len(group) - 1):
                qml.CNOT(wires=[group[i], group[i+1]])
            # Close the ring
            qml.CNOT(wires=[group[-1], group[0]])

    def _fully_connected_entanglement_block(self) -> None:
        """Apply a fully-connected entanglement block by applying CNOT between every pair of distinct qubits."""
        for i in range(self.n_qubits):
            for j in range(i+1, self.n_qubits):
                qml.CNOT(wires=[i, j])

    def _global_entanglement_block(self) -> None:
        """Apply a global ring-plus-diagonal entanglement block for complete connectivity.

        First, a ring of CNOT gates is applied over all qubits. Then, if the number of qubits is even,
        additional diagonal CNOT connections are made between qubits i and i + n_qubits/2.
        """
        # Ring entanglement over all qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i+1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Diagonal connectivity if n_qubits is even
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                qml.CNOT(wires=[i, i + half])

    def _apply_crx(self, layer_features: np.ndarray, crx_scale: float) -> None:
        """Apply a fixed two-qubit CRX gate based on inter-group feature correlations.

        The angle is computed using the difference between the sum of the first half and the sum of
        the second half of the layer's features.

        Args:
            layer_features (np.ndarray): The 1D array of features for the current layer (length = n_qubits).
            crx_scale (float): Scaling factor for the CRX gate.
        """
        half = len(layer_features) // 2
        sum_first = np.sum(layer_features[:half])
        sum_second = np.sum(layer_features[half:])
        angle = crx_scale * (sum_first - sum_second)
        # Apply the CRX gate on a fixed pair of qubits (e.g., wires 0 and 1)
        qml.CRX(phi=angle, wires=[0, 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Permutation with Layer-Specific Rotation and CRX Enhancement feature map.

        The 80-dimensional input vector is divided into 8 layers (groups) of 10 features each. For each layer:
          1. A dynamic rotation schedule is applied to each qubit using one of the six permutations of RX, RY and RZ.
             The rotation angles are computed as a_l*x, b_l*x, and c_l*x according to the chosen permutation.
          2. An extra RX rotation is applied on each qubit, with an angle computed from the sum of three selected
             features (with scaling factor d_l).
          3. A cyclic permutation operator (P1) is applied to rapidly mix qubit assignments.
          4. A fixed two-qubit CRX gate is applied, whose angle encodes inter-group feature correlations.
          5. An entanglement block is applied; even layers use a group-based entanglement block, while odd layers
             use a fully-connected entanglement block.
          6. A second cyclic permutation operator (P2) is applied.
          7. A global ring-plus-diagonal entanglement block is applied to ensure comprehensive connectivity.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features = self.num_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input dimension must be {total_features}.")

        # Define all 6 possible permutations for the rotation schedule
        rotations_permutations = [
            ['RX', 'RY', 'RZ'],
            ['RX', 'RZ', 'RY'],
            ['RY', 'RX', 'RZ'],
            ['RY', 'RZ', 'RX'],
            ['RZ', 'RX', 'RY'],
            ['RZ', 'RY', 'RX']
        ]

        # Mapping from gate name to the PennyLane rotation operation
        rotation_gate_map = {
            'RX': qml.RX,
            'RY': qml.RY,
            'RZ': qml.RZ
        }

        # Process each layer
        for layer in range(self.num_layers):
            group_start = layer * self.n_qubits
            layer_features = x[group_start: group_start + self.n_qubits]

            # Select the rotation order based on layer index cycling through 6 permutations
            rotation_order = rotations_permutations[layer % len(rotations_permutations)]
            scaling_factors = [self.a_list[layer], self.b_list[layer], self.c_list[layer]]

            # Apply layer-specific rotations for each qubit
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]
                for idx, gate_name in enumerate(rotation_order):
                    angle = scaling_factors[idx] * feature_val
                    rotation_gate_map[gate_name](phi=angle, wires=[qubit])

            # Apply extra RX rotation using the sum of selected features
            extra_sum = sum(x[group_start + idx] for idx in self.extra_indices_rx)
            extra_angle = self.d_list[layer] * extra_sum
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_angle, wires=[qubit])

            # First cyclic permutation (P1) after rotation stage
            self._cyclic_permutation()

            # Apply the fixed two-qubit CRX gate encoding inter-group correlations
            self._apply_crx(layer_features, self.crx_list[layer])

            # Apply entanglement block based on layer parity
            if layer % 2 == 0:
                # Even layers: group-based entanglement
                self._group_entanglement_block()
            else:
                # Odd layers: fully-connected entanglement
                self._fully_connected_entanglement_block()

            # Second cyclic permutation (P2)
            self._cyclic_permutation()

            # Apply global ring-plus-diagonal entanglement block
            self._global_entanglement_block()
