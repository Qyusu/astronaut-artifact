import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingAxisDualStagePermutedFeatureMap(BaseFeatureMap):
    """Alternating Axis Dual-Stage Permuted Feature Map class.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state by partitioning the data
    into 8 layers via a round-robin permutation. For each layer l and for each qubit j, the corresponding feature
    x[8*j + l] is used for encoding. In even layers (l even), the encoding applies an RX rotation followed by an
    RZ rotation with angles scaled by π; in odd layers (l odd), the order is reversed (RZ then RX). 
    After the local rotations, a dual-stage entanglement scheme is applied: a circular entangler using CNOT gates
    to connect each qubit to its nearest neighbor in a ring, and a star-pattern entangler that links a designated hub
    qubit (default qubit 0) to all other qubits. This design enhances both local and global correlations, improving 
    the feature map's expressivity on NISQ devices.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, rotation_scale: float = np.pi) -> None:
        """
        Initialize the Alternating Axis Dual-Stage Permuted Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers (or round-robin partitions). Default is 8.
            hub (int, optional): The hub qubit used in the star-pattern entanglement. Default is 0.
            rotation_scale (float, optional): Scale factor for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        self.rotation_scale: float = rotation_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Alternating Axis Dual-Stage Permuted Feature Map.

        The input x is expected to have a dimension of n_qubits * n_layers (80 for a 10-qubit system with 8 layers),
        where the feature for the j-th qubit in layer l is given by x[8*j + l]. The encoding for each layer is as follows:
            - For even layers (l even): Apply RX(π*x) followed by RZ(π*x) on each qubit.
            - For odd layers (l odd): Apply RZ(π*x) followed by RX(π*x) on each qubit.
        After the rotations, a dual-stage entanglement is applied:
            1. Circular entangler: Connect each qubit to its neighbor in a ring using CNOT gates.
            2. Star-pattern entangler: Connect a designated hub qubit to all other qubits using CNOT gates.

        Args:
            x (np.ndarray): Input data vector with shape (n_qubits*n_layers,).
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match expected {expected_dim}.")
        
        # Loop over each layer based on the round-robin permutation
        for l in range(self.n_layers):
            # Apply local rotations for each qubit
            for j in range(self.n_qubits):
                index = j * self.n_layers + l  # Feature index for qubit j in layer l (x[8*j+l])
                feature = x[index]
                angle = self.rotation_scale * feature
                if l % 2 == 0:
                    # Even layer: apply RX first, then RZ
                    qml.RX(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
                else:
                    # Odd layer: apply RZ first, then RX
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])
            
            # Apply circular entangler: connect each qubit with its nearest neighbor in a ring
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # Apply star-pattern entangler: connect the hub qubit to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])
