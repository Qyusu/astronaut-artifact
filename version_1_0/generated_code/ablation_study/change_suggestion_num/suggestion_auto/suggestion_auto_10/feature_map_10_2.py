import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Extended Re-uploading Map with Double Permutation and CRZ Gate

    This quantum feature map processes an 80-dimensional input by segmenting it into 8 groups of 10 features.
    The circuit re-uploads data over 9 layers on a 10-qubit system. Each layer applies a dynamic rotation
    schedule (cycling through all six permutations of RX, RZ, and RY) with fixed linear scaling
    parameters, an extra RX gate re-uploading additional inter-feature correlations, two cyclic
    permutation operators, a fixed two-qubit CRZ gate encoding inter-group differences, and an
    alternating entanglement block (alternating between fully connected and ring-plus-diagonal CNOT
    configurations).
    """

    def __init__(
        self,
        n_qubits: int,
        a_list: Optional[List[float]] = None,
        b_list: Optional[List[float]] = None,
        c_list: Optional[List[float]] = None,
        d_list: Optional[List[float]] = None,
        crz_list: Optional[List[float]] = None,
        extra_indices_rx: Optional[List[int]] = None
    ) -> None:
        """
        Initialize the Extended Re-uploading Map with Double Permutation and CRZ Gate feature map.

        Args:
            n_qubits (int): Number of qubits. Expected to be 10 for an 80-dimensional input.
            a_list (List[float], optional): Scaling factors for the first rotation in each layer.
                Defaults to [pi/4] * 9.
            b_list (List[float], optional): Scaling factors for the second rotation in each layer.
                Defaults to [pi/4] * 9.
            c_list (List[float], optional): Scaling factors for the third rotation in each layer.
                Defaults to [pi/4] * 9.
            d_list (List[float], optional): Scaling factors for the extra RX gate in each layer.
                Defaults to [pi/16] * 9.
            crz_list (List[float], optional): Scaling factors for the CRZ gate in each layer.
                Defaults to [pi/8] * 9.
            extra_indices_rx (List[int], optional): Indices (within each layer) used to compute the extra RX angle.
                Defaults to [0, 1, 2].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Ensure that n_qubits evenly divides 80 (e.g., 10 qubits for an 80-dimensional input)
        if 80 % n_qubits != 0:
            raise ValueError(f"n_qubits must evenly divide 80 (got n_qubits={n_qubits}).")

        # The input is segmented into groups of size n_qubits; there are 8 groups for an 80-dim input.
        self.num_groups = 80 // self.n_qubits
        # The design re-uploads data over 9 layers, independent of the data segmentation.
        self.num_layers = 9

        default_a = np.pi / 4
        default_b = np.pi / 4
        default_c = np.pi / 4
        default_d = np.pi / 16
        default_crz = np.pi / 8

        self.a_list = a_list if a_list is not None else [default_a] * self.num_layers
        self.b_list = b_list if b_list is not None else [default_b] * self.num_layers
        self.c_list = c_list if c_list is not None else [default_c] * self.num_layers
        self.d_list = d_list if d_list is not None else [default_d] * self.num_layers
        self.crz_list = crz_list if crz_list is not None else [default_crz] * self.num_layers

        self.extra_indices_rx = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]
        for idx in self.extra_indices_rx:
            if idx < 0 or idx >= self.n_qubits:
                raise ValueError(f"Each index in extra_indices_rx must be between 0 and {self.n_qubits - 1}.")

    def _cyclic_permutation(self) -> None:
        """Apply a cyclic permutation across all qubits using SWAP gates."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])
        qml.SWAP(wires=[self.n_qubits - 1, 0])

    def _fully_connected_entanglement_block(self) -> None:
        """Apply a fully connected entanglement block using CNOT gates between every pair of distinct qubits."""
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CNOT(wires=[i, j])

    def _ring_plus_diagonal_entanglement_block(self) -> None:
        """Apply a ring-plus-diagonal entanglement block using CNOT gates.

        First, a ring of CNOT gates is applied over consecutive qubits, and then additional diagonal
        connections are made if the number of qubits is even.
        """
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                qml.CNOT(wires=[i, i + half])

    def _apply_crz(self, layer_features: np.ndarray, crz_scale: float) -> None:
        """Apply a fixed two-qubit CRZ gate based on inter-group feature differences.

        The rotation angle is computed as the difference between the sum of the first half and the
        second half of the layer's features, scaled by crz_scale.

        Args:
            layer_features (np.ndarray): 1D array of features for the current layer (length = n_qubits).
            crz_scale (float): Scaling factor for the CRZ gate.
        """
        half = len(layer_features) // 2
        sum_first = np.sum(layer_features[:half])
        sum_second = np.sum(layer_features[half:])
        angle = crz_scale * (sum_first - sum_second)
        qml.CRZ(phi=angle, wires=[0, 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Extended Re-uploading Map with Double Permutation and CRZ Gate.

        The 80-dimensional input vector is segmented into 8 groups (each of size 10). The circuit consists
        of 9 layers. In each layer, the following operations are performed:
          1. Data re-uploading via a dynamic rotation schedule that cycles through all six permutations
             of RX, RZ, and RY. The rotation angles on each qubit are computed as a linear function of the
             corresponding feature and a layer-specific scaling parameter (a, b, c).
          2. An extra RX gate is applied on every qubit, with its angle determined by the sum of three
             selected features scaled by d.
          3. A first cyclic permutation (P1) is applied to mix the qubit assignments.
          4. A fixed two-qubit CRZ gate encodes inter-group differences via a linear function of the feature
             sums, scaled by crz.
          5. A second cyclic permutation (P2) is applied.
          6. An entanglement block is applied that alternates between fully connected and ring-plus-diagonal
             CNOT configurations.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input dimension must be 80.")

        # Define all 6 possible permutations for the rotation schedule (over the sequence: RX, RZ, RY)
        rotation_permutations = [
            ['RX', 'RZ', 'RY'],
            ['RX', 'RY', 'RZ'],
            ['RZ', 'RX', 'RY'],
            ['RZ', 'RY', 'RX'],
            ['RY', 'RX', 'RZ'],
            ['RY', 'RZ', 'RX']
        ]

        # Mapping from gate name to the corresponding PennyLane rotation operation
        rotation_gate_map = {
            'RX': qml.RX,
            'RY': qml.RY,
            'RZ': qml.RZ
        }

        for layer in range(self.num_layers):
            # Select a group of features by cycling through the available 8 groups
            group_index = layer % self.num_groups
            group_start = group_index * self.n_qubits
            group_features = x[group_start: group_start + self.n_qubits]

            # Select the rotation order for this layer based on the layer index
            current_permutation = rotation_permutations[layer % len(rotation_permutations)]
            scaling_factors = [self.a_list[layer], self.b_list[layer], self.c_list[layer]]

            # Apply dynamic rotation schedule for each qubit
            for qubit in range(self.n_qubits):
                feature_val = group_features[qubit]
                for idx, gate_name in enumerate(current_permutation):
                    angle = scaling_factors[idx] * feature_val
                    rotation_gate_map[gate_name](phi=angle, wires=[qubit])

            # Apply extra RX rotation using the sum of selected features from the current group
            extra_sum = sum(group_features[idx] for idx in self.extra_indices_rx)
            extra_angle = self.d_list[layer] * extra_sum
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_angle, wires=[qubit])

            # First cyclic permutation (P1) to mix qubit assignments
            self._cyclic_permutation()

            # Apply fixed two-qubit CRZ gate to encode inter-group differences
            self._apply_crz(group_features, self.crz_list[layer])

            # Second cyclic permutation (P2)
            self._cyclic_permutation()

            # Apply alternating entanglement block:
            # Even layers use a fully connected topology, odd layers use a ring-plus-diagonal configuration
            if layer % 2 == 0:
                self._fully_connected_entanglement_block()
            else:
                self._ring_plus_diagonal_entanglement_block()
