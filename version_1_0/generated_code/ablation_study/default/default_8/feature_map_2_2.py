import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockOffsetDynamicEntangledFeatureMap(BaseFeatureMap):
    """Block Offset Dynamic Entangled Feature Map.

    This feature map partitions an 80-dimensional feature vector into 10 blocks of 8 features each.
    In each block j (j = 1,...,10), a dynamic offset is applied so that feature k (k = 1,...,8) is mapped
    to qubit q according to the rule:
        q = (k + j) mod Q
    where Q is the number of qubits (default Q = 10).

    Each feature is embedded using a fixed, non-trainable rotation gate with an angle of π multiplied by the
    feature value, i.e., θ = π * x. The rotation axis for each feature is chosen from a block-specific sequence
    that cycles through [RZ, RX, RY]. For block 1 the sequence is defined as:
        S₁ = [RZ, RX, RY, RZ, RX, RY, RZ, RX]
    and for subsequent blocks the sequence is a cyclic permutation of the base set [RZ, RX, RY].

    After completing the rotations for a block, an entanglement layer (a shifted ring of CNOT gates) is inserted
    for selected blocks (by default, after blocks 3 and 6). In the entanglement layer, for each qubit q,
    a CNOT is applied with target (q + σ) mod Q, where the shift constant σ is by default 1.

    Overall, the unitary constructed is:
        U(x) = ∏₍j=1₎^(10) [ U_ent^(j) · (∏₍k=1₎^(8) R_{v_j(k)}(π * x_(8(j-1)+k)) ) ]

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        theta_scale (float): Scaling factor for the rotation angles. Default is π.
        entangle_blocks (list): List of block indices (1-indexed) after which an entanglement layer is inserted.
                                Default is [3, 6].
        sigma (int): Shift constant for the entanglement ring. Default is 1.
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = np.pi, entangle_blocks: list = None, sigma: int = 1) -> None:
        """Initialize the Block Offset Dynamic Entangled Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is π.
            entangle_blocks (list, optional): Block numbers (1-indexed) after which to insert an entanglement layer.
                                              If None, defaults to [3, 6].
            sigma (int, optional): Shift constant for the entanglement layer. Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        self.sigma: int = sigma
        self.entangle_blocks: list = entangle_blocks if entangle_blocks is not None else [3, 6]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Block Offset Dynamic Entangled Feature Map.

        The 80-dimensional input is partitioned into 10 blocks of 8 features each. For block j (1-indexed) and feature
        k (1-indexed) within the block, the feature x[8*(j-1) + (k-1)] is embedded by applying a rotation gate with
        angle θ = theta_scale * x and on qubit q = (k + j) mod n_qubits. The rotation axis is selected from a block-specific
        sequence, defined as a cyclic permutation of the base axes [RZ, RX, RY]:
            v_j(k) = [RZ, RX, RY][((k - 1) + (j - 1)) mod 3]
        After processing a block, if the block index j is one of the designated entanglement blocks (default: 3 and 6), a
        shifted ring of CNOT gates is applied across all qubits, with each qubit q acting as control and the target
        being (q + sigma) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Constants for block structure
        block_count: int = 10
        features_per_block: int = 8
        total_features: int = block_count * features_per_block
        
        if x.shape[0] != total_features:
            raise ValueError(f"Input data must have {total_features} features, but got {x.shape[0]}")
        
        # Base sequence of rotation gates
        base_axes = [qml.RZ, qml.RX, qml.RY]

        # Process each block (blocks are 1-indexed)
        for j in range(1, block_count + 1):
            for k in range(1, features_per_block + 1):
                # Compute global feature index (0-indexed)
                feature_index: int = (j - 1) * features_per_block + (k - 1)
                
                # Determine qubit assignment with dynamic offset: q = (k + j) mod n_qubits
                qubit: int = (k + j) % self.n_qubits
                
                # Select rotation axis from block-specific cyclic sequence
                # For block j, the rotation operator for feature k is given by a cyclic permutation with offset (j-1)
                rotation_op = base_axes[((k - 1 + (j - 1)) % 3)]
                
                # Compute rotation angle: θ = theta_scale * x[feature_index]
                angle: float = self.theta_scale * x[feature_index]
                
                # Apply the rotation gate on the designated qubit
                rotation_op(phi=angle, wires=[qubit])
            
            # Insert entanglement layer after designated blocks
            if j in self.entangle_blocks:
                for q in range(self.n_qubits):
                    target: int = (q + self.sigma) % self.n_qubits
                    qml.CNOT(wires=[q, target])
