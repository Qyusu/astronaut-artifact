import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Strictly Calibrated Rotation Map with Pre-Entanglement Permutation Feature Map

    This feature map encodes an 80-dimensional input by dividing it into 8 layers (groups) of 10 features each.
    Each layer applies a uniform rotation sequence (RX, RZ, RY) on each qubit using fixed linear functions of the input,
    with scaling factors that are continuously recalibrated in-situ. An additional RX rotation is applied based on the sum
    of three pre-selected features. Immediately after the rotations, a cyclic permutation is performed to mix the
    qubit assignments. Finally, two tiers of entanglement are applied:
      1. A group-based entanglement block that entangles qubits within defined subgroups.
      2. A global ring-plus-diagonal entanglement block that secures robust connectivity across the qubits.

    Note: n_qubits must evenly divide 80 (e.g., 10 qubits for 80 features).
    """

    def __init__(
        self,
        n_qubits: int,
        a_prime_list: Optional[List[float]] = None,
        b_prime_list: Optional[List[float]] = None,
        c_prime_list: Optional[List[float]] = None,
        d_prime_list: Optional[List[float]] = None,
        extra_indices_rx: Optional[List[int]] = None
    ) -> None:
        """
        Initialize the Strictly Calibrated Rotation Map with Pre-Entanglement Permutation feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (e.g., 10 qubits for 80 features).
            a_prime_list (List[float], optional): Scaling factors for the RX rotation in each layer.
                Defaults to [pi/4] * num_layers.
            b_prime_list (List[float], optional): Scaling factors for the RZ rotation in each layer.
                Defaults to [pi/4] * num_layers.
            c_prime_list (List[float], optional): Scaling factors for the RY rotation in each layer.
                Defaults to [pi/4] * num_layers.
            d_prime_list (List[float], optional): Scaling factors for the extra RX rotation in each layer.
                Defaults to [pi/8] * num_layers.
            extra_indices_rx (List[int], optional): Indices (within each group of features) used to compute the extra RX angle.
                Defaults to [0, 1, 2].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 (e.g., 10 qubits for 80 features).")
        self.num_layers = 80 // n_qubits

        # Set default scaling parameters if not provided
        default_a = np.pi / 4
        default_b = np.pi / 4
        default_c = np.pi / 4
        default_d = np.pi / 8
        self.a_prime_list = a_prime_list if a_prime_list is not None else [default_a] * self.num_layers
        self.b_prime_list = b_prime_list if b_prime_list is not None else [default_b] * self.num_layers
        self.c_prime_list = c_prime_list if c_prime_list is not None else [default_c] * self.num_layers
        self.d_prime_list = d_prime_list if d_prime_list is not None else [default_d] * self.num_layers

        # Set default indices for extra RX rotation (used to sum selected features)
        self.extra_indices_rx = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]
        for idx in self.extra_indices_rx:
            if idx < 0 or idx >= self.n_qubits:
                raise ValueError(f"Each index in extra_indices_rx must be between 0 and {self.n_qubits - 1}.")

    def apply_pre_entanglement_permutation(self) -> None:
        """Apply a cyclic permutation on the qubits using SWAP gates to mix qubit assignments."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def group_entanglement_block(self) -> None:
        """Apply a group-based entanglement block on defined subgroups of qubits.

        For n_qubits that are even, the qubits are split into two equal groups, and a ring of CNOT gates is applied within each group.
        If n_qubits is odd, the entire set of qubits is treated as a single group.
        """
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
        """Apply a global ring-plus-diagonal entanglement block using CNOT gates.

        A ring of nearest-neighbor CNOTs is applied over all qubits, followed by additional diagonal connections if possible.
        """
        # Ring entanglement over all qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Diagonal (staggered) connectivity: if n_qubits is even, connect qubit i with qubit i + n_qubits//2
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Strictly Calibrated Rotation Map with Pre-Entanglement Permutation feature map.

        The 80-dimensional input vector is divided into 8 layers (groups) of 10 features each. For each layer:
          1. Apply a uniform sequence of rotations, RX, RZ, and RY, on each qubit using scaling factors a^(l), b^(l), c^(l).
          2. Apply an additional RX rotation on all qubits where the angle is computed as d^(l) times the sum of three selected features.
          3. Immediately perform a cyclic permutation to mix qubit assignments.
          4. Apply a two-tier entanglement block: first a group-based CNOT entanglement, then a global ring-plus-diagonal CNOT network.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features = self.num_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input dimension must be {total_features}.")

        for layer in range(self.num_layers):
            group_start = layer * self.n_qubits
            
            # Apply uniform rotation sequence on each qubit in the current group
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]
                # RX rotation with scaling factor a^(l)
                qml.RX(phi=self.a_prime_list[layer] * feature_val, wires=[qubit])
                # RZ rotation with scaling factor b^(l)
                qml.RZ(phi=self.b_prime_list[layer] * feature_val, wires=[qubit])
                # RY rotation with scaling factor c^(l)
                qml.RY(phi=self.c_prime_list[layer] * feature_val, wires=[qubit])
            
            # Compute the extra RX rotation angle from the sum of three selected features in this group
            extra_sum = sum(x[group_start + idx] for idx in self.extra_indices_rx)
            extra_angle = self.d_prime_list[layer] * extra_sum
            
            # Apply the extra RX rotation uniformly to all qubits in the current group
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_angle, wires=[qubit])
            
            # Apply the cyclic permutation immediately after the rotations
            self.apply_pre_entanglement_permutation()
            
            # First, apply group-based entanglement on defined subgroups
            self.group_entanglement_block()
            
            # Then, apply the global ring-plus-diagonal entanglement block
            self.global_entanglement_block()
