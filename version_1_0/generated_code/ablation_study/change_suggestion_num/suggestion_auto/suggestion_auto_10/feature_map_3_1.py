import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SeedFeatureMap(BaseFeatureMap):
    """
    Dynamic Rotation Cycle with Fully Connected Entanglement Feature Map.

    This feature map encodes an 80-dimensional input into a multi-layer quantum circuit for a n-qubit system.
    The 80 features are partitioned into n_qubits groups (each of size 80/n_qubits), so that every qubit j
    is associated with a group of features. In each layer l (there are num_layers = 80/n_qubits layers), the qubit j
    is rotated by three gates whose order changes cyclically across layers: for example,
      - layer 0 uses RX, RY, RZ
      - layer 1 uses RY, RZ, RX
      - layer 2 uses RZ, RX, RY
    with scaling factors λ, μ, ν respectively. An additional RY rotation is applied using an angle computed
    as κ times the sum of two designated features from the same group (taken cyclically from the group).

    The entanglement stage is composed of three parts:
      1. A ring of CNOT gates connecting each qubit with its nearest neighbor.
      2. A diagonal (staggered) entanglement block using CZ gates pairing qubits separated by n_qubits//2.
      3. In selected layers (here, when layer index mod 3 == 0), a fully connected entanglement block
         is applied via CZ gates between all distinct pairs of qubits.

    Finally, between layers a dynamic predetermined permutation operator is applied. This operator is
    realized as a fixed circulant permutation (implemented by sequential SWAP gates) where the shift
    amount depends on the layer index, ensuring that qubits are reordered in a structured, non-repetitive
    manner to boost global connectivity.

    Note: Although the design is independent of the number of qubits, the current implementation is intended
    for execution on a 10-qubit simulator (resulting in 8 layers, since 80/10 = 8).
    """

    def __init__(self, n_qubits: int, lam: float = np.pi, mu: float = np.pi/2, nu: float = np.pi/3, kappa: float = np.pi/4) -> None:
        """
        Initialize the Dynamic Rotation Cycle with Fully Connected Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the current simulator).
            lam (float): Scaling factor for the first rotation in the dynamic cycle (default: pi).
            mu (float): Scaling factor for the second rotation in the dynamic cycle (default: pi/2).
            nu (float): Scaling factor for the third rotation in the dynamic cycle (default: pi/3).
            kappa (float): Scaling factor for the additional RY rotation based on a linear combination of features (default: pi/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Partition the 80-dimensional input into n_qubits groups; each group will have num_layers features
        self.num_layers: int = 80 // self.n_qubits
        self.lam: float = lam
        self.mu: float = mu
        self.nu: float = nu
        self.kappa: float = kappa

        # Define dynamic rotation orders which cycle every layer
        # In each tuple, the gate and its associated scaling factor are paired
        # Order 0: RX, RY, RZ
        # Order 1: RY, RZ, RX
        # Order 2: RZ, RX, RY
        self.rotation_orders: List[List] = [
            [(qml.RX, self.lam), (qml.RY, self.mu), (qml.RZ, self.nu)],
            [(qml.RY, self.lam), (qml.RZ, self.mu), (qml.RX, self.nu)],
            [(qml.RZ, self.lam), (qml.RX, self.mu), (qml.RY, self.nu)]
        ]

    def apply_cyclic_permutation(self, shift: int = 1) -> None:
        """
        Apply a cyclic permutation on the qubit register using SWAP gates.

        This method performs a cyclic shift of the qubit order by repeatedly swapping adjacent qubits.

        Args:
            shift (int): Number of single-step cyclic shifts to perform (default: 1).
        """
        for _ in range(shift):
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit of the feature map.

        The 80-dimensional input x is first partitioned into n_qubits groups, each with num_layers features.
        For each layer l (0 to num_layers-1) and each qubit j (0 to n_qubits-1):
          - The main feature value is taken as x[group_start + l], where group_start = j * num_layers.
          - Three rotations are applied on qubit j in an order that dynamically cycles with the layer index.
            The rotation angles are computed by scaling the main feature value with factors lam, mu, nu
            according to the chosen order.
          - An additional RY rotation is applied with an angle given by kappa multiplied by the sum of
            two other designated features from the same group (taken cyclically).

        After the rotations, an entanglement stage is applied consisting of:
          1. A ring (nearest-neighbor) entanglement via CNOT gates.
          2. A diagonal (staggered) entanglement block via CZ gates pairing qubits separated by n_qubits//2.
          3. In layers where (l mod 3 == 0), an extra fully connected entanglement block via CZ gates
             across all distinct pairs of qubits.

        Finally, a dynamic predetermined permutation operator (realized as a circulant permutation using SWAP gates)
        is applied between layers to reorder the qubits and enhance global connectivity.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Loop over each layer. For a 10-qubit system, self.num_layers = 80 // 10 = 8.
        for l in range(self.num_layers):
            # Data encoding: For each qubit, encode its corresponding feature and an extra feature combination.
            for qubit in range(self.n_qubits):
                group_start: int = qubit * self.num_layers
                # Main feature for current layer and qubit
                main_feature: float = x[group_start + l]
                
                # Apply the dynamic rotation cycle based on the current layer
                rotation_order = self.rotation_orders[l % 3]
                for gate_func, scale in rotation_order:
                    gate_func(phi=scale * main_feature, wires=[qubit])
                
                # Additional rotation: use a linear combination (here, sum) of two other features from the same group
                extra_index1: int = group_start + ((l + 1) % self.num_layers)
                extra_index2: int = group_start + ((l + 2) % self.num_layers)
                extra_angle: float = self.kappa * (x[extra_index1] + x[extra_index2])
                qml.RY(phi=extra_angle, wires=[qubit])
            
            # Entanglement Stage
            # 1. Ring entanglement: Apply CNOT gates between each qubit and its nearest neighbor (cyclic boundary)
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
            
            # 2. Diagonal (staggered) entanglement: Pair qubits separated by n_qubits//2
            half: int = self.n_qubits // 2
            for i in range(half):
                target: int = i + half
                if target < self.n_qubits:
                    qml.CZ(wires=[i, target])
            
            # 3. Fully connected entanglement block in selected layers (e.g., when l mod 3 == 0)
            if l % 3 == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
            
            # Dynamic predetermined permutation: Apply a circulant permutation with a shift dependent on the layer
            shift: int = (l + 1) % self.n_qubits
            if shift > 0:
                self.apply_cyclic_permutation(shift=shift)
