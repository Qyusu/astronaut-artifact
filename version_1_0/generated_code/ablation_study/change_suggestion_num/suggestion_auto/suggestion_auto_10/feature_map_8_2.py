import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Dynamic Rotation with Uniform Ring-Diagonal Entanglement and Pre-Entanglement Permutation Feature Map

    This feature map encodes an 80-dimensional input by dividing it into 8 layers (groups) of 10 features each.
    In each layer, a dynamic rotation sequence is applied to each qubit. The rotation order is determined by a layer-dependent
    permutation: some layers follow the fixed sequence [RX, RZ, RY] while others use a reordering such as [RX, RY, RZ] to boost expressiveness.
    Each rotation angle is computed as a fixed linear function of the corresponding feature value, with scaling parameters a', b',
    and c' that are updated in situ using noise-aware techniques. An extra RX rotation is applied with an angle computed as d'
    multiplied by the sum of three pre-selected features. Immediately after the rotations, a pre-entanglement cyclic permutation is
    applied to mix the qubit assignments. Finally, a uniform ring-plus-diagonal entanglement block is executed, consisting
    of nearest-neighbor CNOTs arranged in a ring, augmented by diagonal (staggered) connections, to ensure robust global connectivity.

    Note: n_qubits must evenly divide 80 (e.g. 10 qubits for 80 features).
    """

    def __init__(
        self,
        n_qubits: int,
        a_prime_list: Optional[List[float]] = None,
        b_prime_list: Optional[List[float]] = None,
        c_prime_list: Optional[List[float]] = None,
        d_prime_list: Optional[List[float]] = None,
        rotation_orders: Optional[List[List[str]]] = None,
        extra_indices_rx: Optional[List[int]] = None
    ) -> None:
        """
        Initialize the Dynamic Rotation with Uniform Ring-Diagonal Entanglement and Pre-Entanglement Permutation feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (e.g., 10 qubits for 80 features).
            a_prime_list (List[float], optional): Scaling factors for the first rotation in each layer. Defaults to [pi/4] * num_layers.
            b_prime_list (List[float], optional): Scaling factors for the second rotation in each layer. Defaults to [pi/4] * num_layers.
            c_prime_list (List[float], optional): Scaling factors for the third rotation in each layer. Defaults to [pi/4] * num_layers.
            d_prime_list (List[float], optional): Scaling factors for the extra RX rotation in each layer. Defaults to [pi/8] * num_layers.
            rotation_orders (List[List[str]], optional): List of rotation orders per layer (each is a permutation of ['RX', 'RZ', 'RY']).
                For even-indexed layers, the default is ['RX', 'RZ', 'RY'], and for odd-indexed layers, the default is ['RX', 'RY', 'RZ'].
            extra_indices_rx (List[int], optional): Indices (within each group) of the features to be summed for the extra RX rotation.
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

        # Set default rotation orders if not provided
        # Even-indexed layers use fixed order: ['RX', 'RZ', 'RY']
        # Odd-indexed layers use a reordering: ['RX', 'RY', 'RZ']
        if rotation_orders is not None:
            if len(rotation_orders) != self.num_layers:
                raise ValueError(f"rotation_orders must have {self.num_layers} layers.")
            self.rotation_orders = rotation_orders
        else:
            self.rotation_orders = []
            for layer in range(self.num_layers):
                if layer % 2 == 0:
                    self.rotation_orders.append(['RX', 'RZ', 'RY'])
                else:
                    self.rotation_orders.append(['RX', 'RY', 'RZ'])

        # Set default extra feature indices for the extra RX rotation
        self.extra_indices_rx = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]
        for idx in self.extra_indices_rx:
            if idx < 0 or idx >= n_qubits:
                raise ValueError(f"Each index in extra_indices_rx must be between 0 and {n_qubits - 1}.")

    def apply_pre_entanglement_permutation(self) -> None:
        """Apply a cyclic permutation (pre-entanglement) on the qubits using SWAP gates to mix qubit assignments."""
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def global_entanglement_block(self) -> None:
        """Apply a uniform ring-plus-diagonal entanglement block using CNOT gates.

        This block consists of a ring of nearest-neighbor CNOTs with an additional diagonal connectivity pattern
        to ensure robust global entanglement.
        """
        # Ring entanglement: nearest-neighbor connections in a ring
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Diagonal (staggered) connectivity: if n_qubits is even, connect qubit i with i + n_qubits//2
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic Rotation with Uniform Ring-Diagonal Entanglement and Pre-Entanglement Permutation feature map.

        The 80-dimensional input vector is divided into 8 layers (groups) of 10 features each. In each layer:
          1. For each qubit, apply a dynamic sequence of rotations in an order specified by the layer's rotation order.
             The rotation angles are computed as a fixed linear function (with scaling parameters a', b', and c') of the corresponding feature.
          2. Apply an additional RX rotation on each qubit with an angle given by d' times the sum of three pre-selected features.
          3. Immediately apply a pre-entanglement cyclic permutation to mix the qubit assignments.
          4. Apply a uniform ring-plus-diagonal entanglement block using CNOT gates to ensure robust global connectivity.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        total_features = self.num_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input dimension must be {total_features}.")

        for layer in range(self.num_layers):
            group_start = layer * self.n_qubits
            order = self.rotation_orders[layer]

            # Apply the dynamic rotation sequence for each qubit in the current group
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]

                # First rotation using scaling factor a'
                if order[0] == 'RX':
                    qml.RX(phi=self.a_prime_list[layer] * feature_val, wires=[qubit])
                elif order[0] == 'RZ':
                    qml.RZ(phi=self.a_prime_list[layer] * feature_val, wires=[qubit])
                elif order[0] == 'RY':
                    qml.RY(phi=self.a_prime_list[layer] * feature_val, wires=[qubit])

                # Second rotation using scaling factor b'
                if order[1] == 'RX':
                    qml.RX(phi=self.b_prime_list[layer] * feature_val, wires=[qubit])
                elif order[1] == 'RZ':
                    qml.RZ(phi=self.b_prime_list[layer] * feature_val, wires=[qubit])
                elif order[1] == 'RY':
                    qml.RY(phi=self.b_prime_list[layer] * feature_val, wires=[qubit])

                # Third rotation using scaling factor c'
                if order[2] == 'RX':
                    qml.RX(phi=self.c_prime_list[layer] * feature_val, wires=[qubit])
                elif order[2] == 'RZ':
                    qml.RZ(phi=self.c_prime_list[layer] * feature_val, wires=[qubit])
                elif order[2] == 'RY':
                    qml.RY(phi=self.c_prime_list[layer] * feature_val, wires=[qubit])

            # Compute the extra RX rotation angle from the sum of three pre-selected features in this group
            extra_sum = sum(x[group_start + idx] for idx in self.extra_indices_rx)
            extra_angle = self.d_prime_list[layer] * extra_sum
            
            # Apply the extra RX rotation uniformly to all qubits in the current group
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_angle, wires=[qubit])

            # Apply the pre-entanglement cyclic permutation
            self.apply_pre_entanglement_permutation()

            # Apply the uniform ring-plus-diagonal entanglement block
            self.global_entanglement_block()
