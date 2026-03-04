import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Dynamic Rotation with Bipartite Entanglement Map
    
    This feature map encodes an 80-dimensional input (obtained via PCA reduction) by dividing
    it into 8 groups of 10 features, each of which is processed on a 10-qubit system over 8 layers.
    In each layer:
      - The 10 features are mapped to quantum states using a series of single-qubit rotations (RX, RZ, RY)
        whose order is dynamically and cyclically permuted based on the layer index. The rotation angles are
        computed by scaling the feature values with offline-determined parameters (a, b, c for the three rotations).
      - An additional RX gate is applied to all qubits with an angle determined by the sum of three selected
        features (scaled by parameter d), and an extra RZ gate is applied with an angle computed from the difference
        between two other selected features (scaled by parameter e).
      - A two-part entanglement block follows. First, a combined ring and diagonal (staggered) entanglement
        operation is applied. Then, in selected layers, an additional bipartite entanglement block further
        couples qubits from two distinct groups.
      - A fixed cyclic permutation of qubits is applied between layers to ensure uniform inter-qubit interaction.
    
    The overall circuit is given by:
      |Φ(x)⟩ = ∏ₗ₌₁⁸ [ P^(l) · U_ent^(ring+diag) · U_ent^(bip, l) · ( ⨂ⱼ₌₁¹⁰ ( R_{πₗ(1)}(aₗ·x_{10(l-1)+j})
              R_{πₗ(2)}(bₗ·x_{10(l-1)+j}) · R_{πₗ(3)}(cₗ·x_{10(l-1)+j}) · Rₓ(dₗ·Σ_{k}x_{10(l-1)+jₖ}) ·
              R_z(eₗ·(x_{10(l-1)+j'}-x_{10(l-1)+j'')) ) ) ] |0⟩^(⊗10)
    where the permutation πₗ cyclically changes the order of the single-qubit rotations in each layer.
    """

    def __init__(self, 
                 n_qubits: int,
                 a_list: Optional[List[float]] = None,
                 b_list: Optional[List[float]] = None,
                 c_list: Optional[List[float]] = None,
                 d_list: Optional[List[float]] = None,
                 e_list: Optional[List[float]] = None,
                 extra_indices_rx: Optional[List[int]] = None,
                 extra_indices_rz: Optional[List[int]] = None) -> None:
        """
        Initialize the Dynamic Rotation with Bipartite Entanglement Map feature map.
        
        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input divided into 8 layers).
            a_list (List[float], optional): List of scaling factors for the first rotation in each layer. 
                                              Defaults to [π/4] * num_layers.
            b_list (List[float], optional): List of scaling factors for the second rotation in each layer. 
                                              Defaults to [π/4] * num_layers.
            c_list (List[float], optional): List of scaling factors for the third rotation in each layer. 
                                              Defaults to [π/4] * num_layers.
            d_list (List[float], optional): List of scaling factors for the extra RX rotation in each layer. 
                                              Defaults to [π/4] * num_layers.
            e_list (List[float], optional): List of scaling factors for the extra RZ rotation in each layer. 
                                              Defaults to [π/4] * num_layers.
            extra_indices_rx (List[int], optional): Indices (0-indexed) of the three features in each group to be summed for
                                                      the extra RX rotation. Defaults to [0, 1, 2].
            extra_indices_rz (List[int], optional): Indices (0-indexed) of the two features in each group whose difference is
                                                      used for the extra RZ rotation. Defaults to [3, 4].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = 80 // self.n_qubits  # Divide 80 features into groups of n_qubits

        # If the parameter lists are not provided, initialize them with default values (π/4) for each layer
        default_value = np.pi / 4
        self.a_list: List[float] = a_list if a_list is not None else [default_value] * self.num_layers
        self.b_list: List[float] = b_list if b_list is not None else [default_value] * self.num_layers
        self.c_list: List[float] = c_list if c_list is not None else [default_value] * self.num_layers
        self.d_list: List[float] = d_list if d_list is not None else [default_value] * self.num_layers
        self.e_list: List[float] = e_list if e_list is not None else [default_value] * self.num_layers

        # Extra indices for the additional rotations
        self.extra_indices_rx: List[int] = extra_indices_rx if extra_indices_rx is not None else [0, 1, 2]
        self.extra_indices_rz: List[int] = extra_indices_rz if extra_indices_rz is not None else [3, 4]

    def apply_cyclic_permutation(self) -> None:
        """
        Apply a fixed cyclic permutation operator to rearrange the qubit ordering between layers.
        Implemented as a chain of SWAP gates that shift qubit states by one position.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def entanglement_block(self) -> None:
        """
        Apply a combined ring and diagonal entanglement block.
          - Ring entanglement: Each qubit controls a CNOT on its neighbor in a cyclic manner.
          - Diagonal entanglement: Qubits are connected in pairs across the system.
        """
        # Ring entanglement: connect each qubit with its nearest neighbor in a cyclic fashion
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])

        # Diagonal (staggered) entanglement: connect qubits in two halves
        half = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])

    def bipartite_entanglement(self) -> None:
        """
        Apply an additional bipartite entanglement block that couples qubits from two distinct groups.
        Here, we partition the qubits into two sets and couple them using CZ gates.
        """
        half = self.n_qubits // 2
        for i in range(half):
            target = self.n_qubits - 1 - i
            qml.CZ(wires=[i, target])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dynamic Rotation with Bipartite Entanglement Map feature map.
        
        The 80-dimensional input vector is divided into groups of 'n_qubits' features. For each layer l (0 <= l < num_layers):
          - A cyclic permutation operator is applied between layers (for l > 0).
          - A dynamic permutation of the single-qubit rotations is determined based on the layer index.
          - For every qubit j in the layer:
              * Three single-qubit rotations are applied in the dynamically determined order with angles:
                    first rotation: a_list[l] * x[group_start + j]
                    second rotation: b_list[l] * x[group_start + j]
                    third rotation: c_list[l] * x[group_start + j]
          - An additional RX gate is applied with an angle computed as d_list[l] multiplied by the sum of features
            at positions specified by extra_indices_rx.
          - An additional RZ gate is applied with an angle computed as e_list[l] multiplied by the difference between two
            selected features (as specified by extra_indices_rz).
          - A combined entanglement block (ring and diagonal) is applied.
          - In selected layers (here, for even-indexed layers), an extra bipartite entanglement block is applied.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Base order for rotations
        base_rotations = [qml.RX, qml.RZ, qml.RY]

        for layer in range(self.num_layers):
            # Apply cyclic permutation between layers (skip for the first layer)
            if layer > 0:
                self.apply_cyclic_permutation()

            group_start = layer * self.n_qubits

            # Determine dynamic rotation order by cyclically permuting the base rotations
            shift = layer % 3
            dynamic_order = base_rotations[shift:] + base_rotations[:shift]

            # Apply single-qubit dynamic rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]
                dynamic_order[0](phi=self.a_list[layer] * feature_val, wires=[qubit])
                dynamic_order[1](phi=self.b_list[layer] * feature_val, wires=[qubit])
                dynamic_order[2](phi=self.c_list[layer] * feature_val, wires=[qubit])

            # Additional RX rotation: angle is the scaled sum of selected features from the group
            extra_rx_sum = 0.0
            for idx in self.extra_indices_rx:
                extra_rx_sum += x[group_start + idx]
            extra_rx_angle = self.d_list[layer] * extra_rx_sum
            for qubit in range(self.n_qubits):
                qml.RX(phi=extra_rx_angle, wires=[qubit])

            # Additional RZ rotation: angle is the scaled difference between two selected features
            diff = x[group_start + self.extra_indices_rz[0]] - x[group_start + self.extra_indices_rz[1]]
            extra_rz_angle = self.e_list[layer] * diff
            for qubit in range(self.n_qubits):
                qml.RZ(phi=extra_rz_angle, wires=[qubit])

            # Apply the combined entanglement block (ring + diagonal)
            self.entanglement_block()

            # In selected layers (e.g., even-indexed layers), apply additional bipartite entanglement
            if layer % 2 == 0:
                self.bipartite_entanglement()
