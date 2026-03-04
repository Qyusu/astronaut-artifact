import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Chain-Linked RY Feature Map

    In this feature map, an 80-dimensional input is partitioned into 8 groups of 10 features each. 
    For every group:
      - Each feature is encoded on a qubit via an RY rotation with angle π*x, 
        where x is the normalized feature value.
      - A cyclic entanglement is applied within the group by connecting qubits in a ring using CZ gates.
    Additionally, to capture global correlations across groups, a chain-linked inter-group entanglement layer is implemented:
      - For every adjacent group pair (groups 0 through 6), a single CZ gate is applied between the last qubit of the preceding group 
        and the first qubit of the subsequent group.
      - Moreover, a Bit Flip Tolerance (BFT) mechanism is integrated by applying an RX rotation with an angle defined by the bft parameter
        on the linking qubit. This parameter can be tuned to mitigate hardware-induced bit flips.

    The implementation is designed to work independently of the number of qubits. 
    Two scenarios are considered:
      1. Disjoint encoding: when the available qubits are sufficient (n_qubits >= blocks * features_per_block), 
         each group is encoded on a distinct set of qubits.
      2. Sequential encoding: when n_qubits equals features_per_block (e.g., 10 qubits), 
         the 8 groups are applied sequentially on the same qubits.
    
    The input x is expected to be an 80-dimensional NumPy array with values in [0.0, 1.0].
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, bft: float = 0.0) -> None:
        """
        Initialize the Chain-Linked RY Feature Map.

        Args:
            n_qubits (int): Total number of qubits available for the circuit.
            blocks (int, optional): Number of groups (blocks) to partition the 80 features. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
            bft (float, optional): Bit Flip Tolerance (BFT) parameter, used as the angle for an RX rotation at inter-group links. Defaults to 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.bft: float = bft

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Chain-Linked RY Feature Map.
        
        Depending on the number of available qubits, the encoding is performed in one of two ways:
          1. Disjoint Encoding:
             - If n_qubits >= blocks * features_per_block, each group is encoded on a unique set of qubits.
             - Chain-linked inter-group entanglement is applied between consecutive groups.
          2. Sequential Encoding:
             - If n_qubits == features_per_block, the same qubits are reused sequentially for all groups.
             - For groups 1 through blocks-1, a chain-linked CZ gate (plus optional BFT RX rotation) is applied before encoding.
        
        Args:
            x (np.ndarray): Input feature vector of shape (blocks * features_per_block, ), i.e., (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be of dimension {expected_dim}.")

        # Case 1: Disjoint encoding if enough qubits are available
        if self.n_qubits >= self.blocks * self.features_per_block:
            # Encode each group on a distinct set of qubits
            for g in range(self.blocks):
                start_index: int = g * self.features_per_block
                group_wires = list(range(start_index, start_index + self.features_per_block))
                # Encode features using RY rotations
                for i, wire in enumerate(group_wires):
                    feature_index: int = start_index + i
                    angle: float = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[wire])
                # Apply cyclic entanglement within the group (ring formation)
                for i in range(len(group_wires)):
                    current_wire: int = group_wires[i]
                    next_wire: int = group_wires[(i + 1) % len(group_wires)]
                    qml.CZ(wires=[current_wire, next_wire])

            # Apply chain-linked inter-group entanglement for adjacent groups
            for g in range(self.blocks - 1):
                # Last qubit of group g and first qubit of group g+1
                wire_prev: int = (g + 1) * self.features_per_block - 1
                wire_next: int = (g + 1) * self.features_per_block
                qml.CZ(wires=[wire_prev, wire_next])
                # Apply Bit Flip Tolerance (BFT) mitigation if parameter is set
                if self.bft != 0.0:
                    qml.RX(phi=self.bft, wires=[wire_next])

        # Case 2: Sequential encoding using the same qubits
        elif self.n_qubits == self.features_per_block:
            # Encode the first group on the available qubits
            for i in range(self.n_qubits):
                feature_index: int = i
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            # Apply cyclic entanglement for the first group
            for i in range(self.n_qubits):
                qml.CZ(wires=[i, (i + 1) % self.n_qubits])
            # Sequentially encode the remaining groups
            for g in range(1, self.blocks):
                # Chain-linked inter-group entanglement: link previous group and current group
                qml.CZ(wires=[self.n_qubits - 1, 0])
                if self.bft != 0.0:
                    qml.RX(phi=self.bft, wires=[0])
                # Encode the current group on the same qubits
                for i in range(self.n_qubits):
                    feature_index: int = g * self.features_per_block + i
                    angle: float = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                # Apply cyclic entanglement for the current group
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
        else:
            raise ValueError(f"For sequential encoding, n_qubits should equal features_per_block ({self.features_per_block}), "
                             f"or disjoint encoding, n_qubits should be at least blocks*features_per_block ({self.blocks * self.features_per_block}).")
        
        return
