import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Ring-Diagonal with Pre-Entanglement Permutation and Limited Dynamic Ordering Feature Map

    This feature map encodes an 80-dimensional input by splitting it into 8 groups of 10 features each.
    For each layer (corresponding to one group) on a 10-qubit device:
      - A sequence of single-qubit rotations is applied with the standard order: RX, RZ, and RY.
      - In one selected layer a limited dynamic reordering is introduced (using an alternative order) to
        slightly vary the encoding and reduce systematic errors.
      - Rotation angles are fixed linear functions of the input features with calibrated scaling factors.
      - An extra RX gate is applied using an angle computed from the sum of three selected features from the group.
      - Immediately before the entanglement block, a cyclic permutation operator is applied to pre-mix qubit states.
      - The entanglement block combines a ring of nearest-neighbor CNOT gates with a diagonal (staggered) connectivity
        pattern to enhance inter-qubit mixing and global connectivity.

    All hyperparameters are non-trainable and are provided through offline calibration.
    """

    def __init__(self,
                 n_qubits: int,
                 a_list: Optional[List[float]] = None,
                 b_list: Optional[List[float]] = None,
                 c_list: Optional[List[float]] = None,
                 d_list: Optional[List[float]] = None,
                 extra_indices_rx: Optional[List[int]] = None) -> None:
        """
        Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this should be 10.
            a_list (List[float], optional): Scaling factors for the first rotation (RX or alternative) per layer.
                                             Defaults to [pi/4] for each layer.
            b_list (List[float], optional): Scaling factors for the second rotation (RZ or alternative) per layer.
                                             Defaults to [pi/4] for each layer.
            c_list (List[float], optional): Scaling factors for the third rotation (RY) per layer.
                                             Defaults to [pi/4] for each layer.
            d_list (List[float], optional): Scaling factors for the extra RX rotation per layer.
                                             Defaults to [pi/4] for each layer.
            extra_indices_rx (List[int], optional): Indices (0-indexed) of the three features in each group used to
                                                    compute the extra RX rotation angle.
                                                    Defaults to [0, 1, 2].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # There are 8 layers since 80 features are split into groups of n_qubits (10 features per group)
        self.num_layers: int = 80 // self.n_qubits
        default_scale = np.pi / 4
        self.a_list: List[float] = a_list if a_list is not None else [default_scale] * self.num_layers
        self.b_list: List[float] = b_list if b_list is not None else [default_scale] * self.num_layers
        self.c_list: List[float] = c_list if c_list is not None else [default_scale] * self.num_layers
        self.d_list: List[float] = d_list if d_list is not None else [default_scale] * self.num_layers
        self.extra_indices_rx: List[int] = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]

    def apply_cyclic_permutation(self) -> None:
        """
        Apply a cyclic permutation on the qubits using a chain of SWAP gates.
        This shifts the state of each qubit to its neighbor, promoting uniform mixing before entanglement.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def entanglement_block(self) -> None:
        """
        Apply the standardized entanglement block.

        The block first creates a ring of nearest-neighbor CNOT gates (with a closing connection from the last
        qubit back to the first) and then applies a diagonal (staggered) connectivity pattern by coupling
        qubits across two halves of the register.
        """
        # Ring of nearest-neighbor entanglement
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Diagonal (staggered) connectivity: Connect qubit i with qubit i + n_qubits/2
        half = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Ring-Diagonal with Pre-Entanglement Permutation and Limited Dynamic Ordering feature map.

        The 80-dimensional input vector is divided into 8 groups of 10 features. For each layer l:
          1. A standard sequence of single-qubit rotations is applied in the order: RX, RZ, RY.
             In one designated layer, a slight reordering (limited dynamic ordering) is introduced.
          2. Each qubit j is rotated by angles computed as fixed linear functions of the corresponding feature
             (scaled by a_list, b_list, and c_list for the three rotations respectively).
          3. An extra RX rotation is applied on all qubits with an angle that is a linear function of the sum
             of three selected features from the group.
          4. A cyclic permutation operator is applied immediately before the entanglement block.
          5. The entanglement block applies a ring of nearest-neighbor CNOT gates and a diagonal connectivity pattern.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Define rotation orders
        default_order = [qml.RX, qml.RZ, qml.RY]
        alternate_order = [qml.RZ, qml.RX, qml.RY]  # Limited dynamic reordering for one selected layer

        for layer in range(self.num_layers):
            group_start = layer * self.n_qubits

            # Choose rotation order: apply limited dynamic reordering for a designated layer (e.g., layer index 3)
            if layer == 3:
                rotation_order = alternate_order
            else:
                rotation_order = default_order

            # Apply single-qubit rotations for each qubit in the current group
            for qubit in range(self.n_qubits):
                feature_value = x[group_start + qubit]
                # First rotation gate
                rotation_order[0](phi=self.a_list[layer] * feature_value, wires=[qubit])
                # Second rotation gate
                rotation_order[1](phi=self.b_list[layer] * feature_value, wires=[qubit])
                # Third rotation gate
                rotation_order[2](phi=self.c_list[layer] * feature_value, wires=[qubit])

            # Apply extra RX rotation, with the angle determined by the sum of three selected features
            extra_rx_sum = sum(x[group_start + idx] for idx in self.extra_indices_rx)
            extra_rx_angle = self.d_list[layer] * extra_rx_sum
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_rx_angle, wires=[qubit])

            # Apply the cyclic permutation operator immediately before the entanglement block
            self.apply_cyclic_permutation()

            # Apply the standardized entanglement block (ring + diagonal connectivity)
            self.entanglement_block()
