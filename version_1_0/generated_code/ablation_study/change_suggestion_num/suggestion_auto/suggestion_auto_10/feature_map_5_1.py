import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SeedFeatureMap(BaseFeatureMap):
    """
    Simplified Eight-Layer Uniform Map with Standardized Ring-Diagonal Entanglement

    This feature map operates on an 80-dimensional PCA-reduced input that is split evenly into
    groups of features. For a 10-qubit device, the input is divided into 8 groups of 10 features each.
    Each group is processed in its own layer (for a total of 8 layers). In each layer, the single-qubit
    rotations applied to every qubit follow a cyclically permuted order of rotation axes (RX, RY, RZ),
    with the order shifting from one layer to the next. The rotation angles are computed as fixed linear functions
    of the input features scaled by pre-calibrated constants (gamma1, gamma2, gamma3).
    After the rotations for a layer, a standardized entanglement block is applied that first establishes
    local correlations via a ring of nearest-neighbor CNOT gates and then promotes global interactions
    with a staggered diagonal entanglement pattern.
    Between layers, a uniform cyclic permutation operator rearranges the qubit assignments, ensuring
    that every qubit eventually interacts with every other qubit.

    The overall circuit for input x is:

    |Φ(x)⟩ = P · U_ent^(ring+diag) · (⊗_{j=1}^{n_qubits} R_{π(l,1)}(γ₁·x_{l*n_qubits+j}) R_{π(l,2)}(γ₂·x_{l*n_qubits+j}) R_{π(l,3)}(γ₃·x_{l*n_qubits+j}))
             for each layer l = 0,...,num_layers-1, with a cyclic permutation P applied between layers.
    """
    def __init__(self, n_qubits: int, 
                 gamma1: float = np.pi/4, 
                 gamma2: float = np.pi/4, 
                 gamma3: float = np.pi/4) -> None:
        """
        Initialize the Simplified Eight-Layer Uniform Map feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            gamma1 (float): Scaling constant for the first rotation in each layer (default: π/4).
            gamma2 (float): Scaling constant for the second rotation in each layer (default: π/4).
            gamma3 (float): Scaling constant for the third rotation in each layer (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Determine the number of layers by dividing the 80-dimensional input into groups of size n_qubits
        self.num_layers: int = int(80 / self.n_qubits)
        self.gamma1: float = gamma1
        self.gamma2: float = gamma2
        self.gamma3: float = gamma3
        # Define cyclic rotation orders. The order of rotation axes is cyclically permuted per layer.
        self.rotation_orders: List[tuple] = [
            ("RX", "RY", "RZ"),
            ("RY", "RZ", "RX"),
            ("RZ", "RX", "RY")
        ]

    def apply_cyclic_permutation(self) -> None:
        """
        Apply a uniform cyclic permutation operator to rearrange the qubit assignments.

        This is implemented by a chain of SWAP gates that cyclically shifts the state of the qubits.
        For example, for qubits [0, 1, 2, ..., n-1], a series of SWAPs between (0,1), (1,2), ..., (n-2, n-1)
        effectively rotates the qubit states.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def entanglement_block(self) -> None:
        """
        Apply the standardized entanglement block consisting of a ring of nearest-neighbor CNOT gates
        followed by a staggered diagonal (global) entanglement via additional CNOT gates.
        """
        # Ring entanglement: connect each qubit to its nearest neighbor in a ring
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])
        
        # Staggered diagonal entanglement: connect qubit i with qubit i + n_qubits/2
        half = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Simplified Eight-Layer Uniform Map with Standardized Ring-Diagonal Entanglement.

        The 80-dimensional input vector is divided into groups of 'n_qubits' features. For each layer l (0 <= l < num_layers):
          - If l > 0, a uniform cyclic permutation operator is applied to rearrange the qubit assignments from the previous layer.
          - The rotation axes order is chosen cyclically based on the layer index.
          - Each qubit j encodes the feature x[l * n_qubits + j] by applying three sequential rotations with angles calculated as
            linear functions of the feature scaled by pre-calibrated constants (gamma1, gamma2, gamma3).
          - A standardized entanglement block (ring + staggered diagonal) is then applied to introduce both local and global correlations.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        for layer in range(self.num_layers):
            # Between layers, apply the cyclic permutation operator to rearrange qubit assignments (skip for the first layer)
            if layer > 0:
                self.apply_cyclic_permutation()
            
            # Determine the rotation order for this layer using cyclic permutation of rotation axes
            rotation_order = self.rotation_orders[layer % len(self.rotation_orders)]
            
            # Each layer encodes a group of features of size 'n_qubits'
            group_start = layer * self.n_qubits
            
            # For each qubit, apply the three rotations in the order specified by rotation_order
            for qubit in range(self.n_qubits):
                feature_val = x[group_start + qubit]
                # Define the scaling factors for the three rotations
                scales = [self.gamma1, self.gamma2, self.gamma3]
                for idx, op in enumerate(rotation_order):
                    angle = scales[idx] * feature_val
                    if op == "RX":
                        qml.RX(phi=angle, wires=[qubit])
                    elif op == "RY":
                        qml.RY(phi=angle, wires=[qubit])
                    elif op == "RZ":
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Apply the standardized entanglement block (ring of CNOTs followed by staggered diagonal CNOTs)
            self.entanglement_block()
