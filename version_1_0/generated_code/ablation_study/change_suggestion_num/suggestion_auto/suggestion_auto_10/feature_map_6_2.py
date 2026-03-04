import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Recalibrated Group-based Dynamic Map with Alternative Extra Rotations
    
    This feature map takes an 80-dimensional input (obtained via PCA) and splits it into 8 groups of 10 features.
    Each group is processed on a 10-qubit device over a separate layer. In each layer:
      - A dynamic ordering of three rotation gates is applied to each qubit. The available orders include:
          [RX, RZ, RY], [RY, RX, RZ], and [RZ, RY, RX]. The order for each layer is chosen cyclically.
      - An extra RX rotation is applied with an angle determined by the sum of three designated features,
        scaled by a fixed factor.
      - An extra RY rotation is applied with an angle computed from the weighted difference between two designated features,
        scaled by a fixed factor.
      - A group-based entanglement block is then applied. The 10 qubits are partitioned into two groups (first 5 and last 5).
        Within each group, intra-group (ring) entanglement is created via CNOT gates, and inter-group entanglement is
        induced by coupling corresponding qubits of the two groups.
      - Finally, a fixed cyclic permutation operator (a chain of SWAP gates) is applied between layers to uniformly mix qubit states.
    
    All scaling factors are non-trainable and predetermined, in line with hardware-aware recalibration protocols.
    """

    def __init__(self, 
                 n_qubits: int,
                 a_list: Optional[List[float]] = None,
                 b_list: Optional[List[float]] = None,
                 c_list: Optional[List[float]] = None,
                 d_list: Optional[List[float]] = None,
                 e_list: Optional[List[float]] = None,
                 extra_indices_rx: Optional[List[int]] = None,
                 extra_indices_ry: Optional[List[int]] = None,
                 weight1: float = 1.0,
                 weight2: float = 1.0) -> None:
        """
        Initialize the Recalibrated Group-based Dynamic Map with Alternative Extra Rotations feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            a_list (List[float], optional): Scaling factors for the first rotation gate in each layer.
                                              Defaults to [pi/4] for each layer.
            b_list (List[float], optional): Scaling factors for the second rotation gate in each layer.
                                              Defaults to [pi/4] for each layer.
            c_list (List[float], optional): Scaling factors for the third rotation gate in each layer.
                                              Defaults to [pi/4] for each layer.
            d_list (List[float], optional): Scaling factors for the extra RX rotation (sum of features) in each layer.
                                              Defaults to [pi/4] for each layer.
            e_list (List[float], optional): Scaling factors for the extra RY rotation (weighted difference) in each layer.
                                              Defaults to [pi/4] for each layer.
            extra_indices_rx (List[int], optional): Indices (0-indexed) of the three features in each group for the extra RX rotation.
                                                    Defaults to [0, 1, 2].
            extra_indices_ry (List[int], optional): Indices (0-indexed) of the two features in each group for the extra RY rotation.
                                                    Defaults to [3, 4].
            weight1 (float): Weight for the first term in the weighted difference for the extra RY rotation. Defaults to 1.0.
            weight2 (float): Weight for the second term in the weighted difference for the extra RY rotation. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = 80 // self.n_qubits  # 80 features divided into groups of n_qubits
        default_val = np.pi / 4
        self.a_list: List[float] = a_list if a_list is not None else [default_val] * self.num_layers
        self.b_list: List[float] = b_list if b_list is not None else [default_val] * self.num_layers
        self.c_list: List[float] = c_list if c_list is not None else [default_val] * self.num_layers
        self.d_list: List[float] = d_list if d_list is not None else [default_val] * self.num_layers
        self.e_list: List[float] = e_list if e_list is not None else [default_val] * self.num_layers
        self.extra_indices_rx: List[int] = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]
        self.extra_indices_ry: List[int] = extra_indices_ry if extra_indices_ry is not None else [3, 4]
        self.weight1: float = weight1
        self.weight2: float = weight2

    def apply_cyclic_permutation(self) -> None:
        """
        Apply a cyclic permutation to the qubits using a chain of SWAP gates.
        This effectively shifts the state of each qubit to its neighbor, ensuring uniform mixing across layers.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def group_entanglement(self) -> None:
        """
        Apply a group-based entanglement block.
        The qubits are partitioned into two fixed groups (e.g., wires [0,1,2,3,4] and [5,6,7,8,9]).
        Intra-group entanglement is achieved via ring-connected CNOT operations, and inter-group
        entanglement is established by coupling corresponding qubits from each group.
        """
        # Define two groups
        group1 = list(range(0, self.n_qubits // 2))
        group2 = list(range(self.n_qubits // 2, self.n_qubits))

        # Intra-group ring entanglement for group1
        for i in range(len(group1)):
            next_i = (i + 1) % len(group1)
            qml.CNOT(wires=[group1[i], group1[next_i]])

        # Intra-group ring entanglement for group2
        for i in range(len(group2)):
            next_i = (i + 1) % len(group2)
            qml.CNOT(wires=[group2[i], group2[next_i]])

        # Inter-group entanglement: couple corresponding qubits from each group
        for i in range(min(len(group1), len(group2))):
            qml.CNOT(wires=[group1[i], group2[i]])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Recalibrated Group-based Dynamic Map with Alternative Extra Rotations.

        The 80-dimensional input vector is divided into 8 groups of 10 features. For each layer l:
          - A dynamic rotation order is chosen from a set of orders (e.g., [RX, RZ, RY], [RY, RX, RZ], [RZ, RY, RX]).
          - Each qubit j in the current group receives three rotations with angles scaled by a_list, b_list, and c_list respectively.
          - An extra RX rotation is applied with an angle computed as d_list[l] multiplied by the sum of features at positions
            specified by extra_indices_rx within the group.
          - An extra RY rotation is applied with an angle computed as e_list[l] multiplied by the weighted difference of two features
            (using weight1 and weight2) specified in extra_indices_ry.
          - A group-based entanglement block is then applied to entangle qubits within and between two fixed groups.
          - A cyclic permutation of qubits is applied between layers (except after the final layer) to ensure uniform connectivity.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Define possible dynamic rotation orders
        rotation_orders = [
            [qml.RX, qml.RZ, qml.RY],
            [qml.RY, qml.RX, qml.RZ],
            [qml.RZ, qml.RY, qml.RX]
        ]

        for layer in range(self.num_layers):
            group_start = layer * self.n_qubits

            # Select dynamic rotation order based on the layer index
            rot_order = rotation_orders[layer % len(rotation_orders)]

            # Apply dynamic rotations on each qubit in the current group
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]
                rot_order[0](phi=self.a_list[layer] * feature_val, wires=[qubit])
                rot_order[1](phi=self.b_list[layer] * feature_val, wires=[qubit])
                rot_order[2](phi=self.c_list[layer] * feature_val, wires=[qubit])

            # Extra RX rotation: angle determined by the sum of designated features
            extra_rx_sum = sum(x[group_start + idx] for idx in self.extra_indices_rx)
            extra_rx_angle = self.d_list[layer] * extra_rx_sum
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_rx_angle, wires=[qubit])

            # Extra RY rotation: angle computed from the weighted difference of two designated features
            weighted_diff = (self.weight1 * x[group_start + self.extra_indices_ry[0]] -
                             self.weight2 * x[group_start + self.extra_indices_ry[1]])
            extra_ry_angle = self.e_list[layer] * weighted_diff
            for qubit in range(self.n_qubits):
                qml.RY(phi=extra_ry_angle, wires=[qubit])

            # Apply the group-based entanglement block
            self.group_entanglement()

            # Apply cyclic permutation between layers (except after the final layer)
            if layer < self.num_layers - 1:
                self.apply_cyclic_permutation()
