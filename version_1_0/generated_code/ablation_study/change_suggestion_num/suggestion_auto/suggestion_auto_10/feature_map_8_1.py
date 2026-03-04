import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Dynamic Rotation Map with In-Situ Calibration and Group-Based Entanglement

    This feature map encodes an 80-dimensional input by dividing it into 8 layers (groups) of 10 features each.
    In each layer, a layer-dependent permutation operator defines the order in which three rotation gates (RX, RZ, RY)
    are applied with fixed linear scaling factors a^(l), b^(l), and c^(l) for the corresponding features.
    An additional RX rotation is applied with a rotation angle computed as d^(l) times the sum of three pre-selected features,
    capturing nuanced inter-feature interactions. After the rotations, a cyclic permutation operator redistributes qubit states,
    followed by a two-tiered entanglement stage: a group-based entanglement block to reinforce local intra-group correlations
    and a global ring-plus-diagonal CNOT network to ensure robust global connectivity.

    The scaling factors a^(l), b^(l), c^(l), d^(l) and the layer-dependent rotation permutation (π_l) are in-situ calibrated.
    This design is optimized for a 10-qubit device (with 80 input features) and supports dynamic error mitigation.
    """

    def __init__(self, 
                 n_qubits: int,
                 a_list: Optional[List[float]] = None,
                 b_list: Optional[List[float]] = None,
                 c_list: Optional[List[float]] = None,
                 d_list: Optional[List[float]] = None,
                 extra_indices_rx: Optional[List[int]] = None,
                 permutations: Optional[List[List[str]]] = None) -> None:
        """
        Initialize the Hybrid Dynamic Rotation Map with In-Situ Calibration and Group-Based Entanglement.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (e.g., 10 qubits for 80 features).
            a_list (List[float], optional): Layer-specific scaling factors for the first rotation in the permutation order.
                                            Defaults to [pi/4]*num_layers.
            b_list (List[float], optional): Layer-specific scaling factors for the second rotation in the permutation order.
                                            Defaults to [pi/4]*num_layers.
            c_list (List[float], optional): Layer-specific scaling factors for the third rotation in the permutation order.
                                            Defaults to [pi/4]*num_layers.
            d_list (List[float], optional): Layer-specific scaling factors for the extra RX rotation.
                                            Defaults to [pi/8]*num_layers.
            extra_indices_rx (List[int], optional): Indices (0-indexed within each group) of the three features used for the
                                                    extra RX rotation. Defaults to [0, 1, 2].
            permutations (List[List[str]], optional): Layer-dependent permutations of rotation gate types. Each inner list
                                                      should be a permutation of ['RX', 'RZ', 'RY'].
                                                      If not provided, defaults to cyclically rotated base permutations.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 (e.g., 10 qubits for 80 features).")
        self.num_layers: int = 80 // n_qubits  # Number of layers/groups

        # Set default scaling parameters if not provided
        default_a = np.pi / 4
        default_b = np.pi / 4
        default_c = np.pi / 4
        default_d = np.pi / 8  # Lower scaling factor for the extra RX rotation
        
        self.a_list: List[float] = a_list if a_list is not None else [default_a] * self.num_layers
        self.b_list: List[float] = b_list if b_list is not None else [default_b] * self.num_layers
        self.c_list: List[float] = c_list if c_list is not None else [default_c] * self.num_layers
        self.d_list: List[float] = d_list if d_list is not None else [default_d] * self.num_layers
        
        # Set default extra feature indices for the extra RX rotation
        self.extra_indices_rx: List[int] = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]
        
        # Set default layer-dependent permutation for rotation gate ordering.
        # Each permutation is a list representing the order of gate types, a permutation of ['RX', 'RZ', 'RY'].
        base_perm = ['RX', 'RZ', 'RY']
        if permutations is not None:
            if len(permutations) != self.num_layers:
                raise ValueError(f"permutations must have {self.num_layers} layers.")
            self.permutations = permutations
        else:
            self.permutations: List[List[str]] = []
            for l in range(self.num_layers):
                # Create a cyclic permutation by rotating base_perm by l positions
                shift = l % len(base_perm)
                perm = base_perm[shift:] + base_perm[:shift]
                self.permutations.append(perm)

    def apply_cyclic_permutation(self) -> None:
        """
        Apply a cyclic permutation over the qubits using a chain of SWAP gates.
        This operation shifts each qubit's state to its neighbor, redistributing qubit assignments.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def group_entanglement_block(self) -> None:
        """
        Apply a group-based entanglement block to reinforce localized intra-group correlations.
        This block applies controlled-NOT gates between selected pairs of qubits in two rounds:
          - First round: even-indexed qubits are entangled with their immediate neighbor.
          - Second round: odd-indexed qubits are entangled with their immediate neighbor.
        """
        # First round: pair even-indexed qubits with the next qubit
        for i in range(0, self.n_qubits - 1, 2):
            qml.CNOT(wires=[i, i + 1])
        # Second round: pair odd-indexed qubits with the next qubit
        for i in range(1, self.n_qubits - 1, 2):
            qml.CNOT(wires=[i, i + 1])

    def global_entanglement_block(self) -> None:
        """
        Apply a global entanglement block consisting of a ring of CNOT gates with an additional diagonal (staggered) connectivity pattern.
        This block ensures robust global connectivity across all qubits.
        """
        # Ring of nearest-neighbor CNOT gates
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Diagonal (staggered) connectivity: connect qubits in the first half with corresponding qubits in the second half
        half = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Dynamic Rotation Map with In-Situ Calibration and Group-Based Entanglement.

        The 80-dimensional input vector is divided into 8 layers (groups) of 10 features each.
        For each layer (l):
          1. For every qubit in the group, apply a sequence of rotations where the order of the rotations is determined
             by a layer-dependent permutation (π_l). The rotation angles are computed as a^(l)*x, b^(l)*x, and c^(l)*x, respectively.
          2. An extra RX rotation is applied on all qubits with an angle computed as d^(l) times the sum of three pre-selected features.
          3. A cyclic permutation operator redistributes qubit assignments.
          4. A group-based entanglement block reinforces localized intra-group correlations.
          5. A global entanglement block (ring-plus-diagonal CNOT network) ensures robust global connectivity.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features = self.num_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input dimension must be {total_features}.")

        # Process each layer of the feature map
        for layer in range(self.num_layers):
            group_start = layer * self.n_qubits
            
            # Retrieve layer-specific scaling parameters
            a = self.a_list[layer]
            b = self.b_list[layer]
            c = self.c_list[layer]
            d = self.d_list[layer]
            
            # Retrieve layer-specific permutation for the rotation order
            perm = self.permutations[layer]
            
            # Apply the rotation sequence for each qubit in the current group
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]
                
                # First rotation according to permutation
                if perm[0] == 'RX':
                    qml.RX(phi=a * feature_val, wires=[qubit])
                elif perm[0] == 'RZ':
                    qml.RZ(phi=a * feature_val, wires=[qubit])
                elif perm[0] == 'RY':
                    qml.RY(phi=a * feature_val, wires=[qubit])
                
                # Second rotation according to permutation
                if perm[1] == 'RX':
                    qml.RX(phi=b * feature_val, wires=[qubit])
                elif perm[1] == 'RZ':
                    qml.RZ(phi=b * feature_val, wires=[qubit])
                elif perm[1] == 'RY':
                    qml.RY(phi=b * feature_val, wires=[qubit])
                
                # Third rotation according to permutation
                if perm[2] == 'RX':
                    qml.RX(phi=c * feature_val, wires=[qubit])
                elif perm[2] == 'RZ':
                    qml.RZ(phi=c * feature_val, wires=[qubit])
                elif perm[2] == 'RY':
                    qml.RY(phi=c * feature_val, wires=[qubit])

            # Compute the extra RX rotation angle from the selected features in this group
            extra_angle = d * sum(x[group_start + idx] for idx in self.extra_indices_rx)
            
            # Apply the extra RX rotation uniformly to all qubits in the group
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_angle, wires=[qubit])

            # Apply the cyclic permutation operator to redistribute qubit assignments
            self.apply_cyclic_permutation()

            # Apply the group-based entanglement block for localized intra-group correlations
            self.group_entanglement_block()

            # Apply the global entanglement block (ring-plus-diagonal) for robust global connectivity
            self.global_entanglement_block()
