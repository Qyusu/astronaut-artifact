import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class OffsetShiftCyclicFeatureMap(BaseFeatureMap):
    """Offset Shift Cyclic Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by cyclically distributing
    features among qubits with an offset determined by the block index. For each feature i (1-indexed),
    we compute δ = floor((i-1)/n_qubits) and assign the feature to qubit q = ((i + δ) mod n_qubits).
    The rotation gate used is selected from a cyclic sequence [RZ, RX, RY] with an additional phase
    shift given by the block index, i.e., the chosen axis is [RZ, RX, RY][((i-1) + (block-1)) mod 3].
    Each feature is encoded with a fixed rotation angle θ = theta_scale * x[i] (default theta_scale = π).
    After processing each block of features, an entanglement layer (a ring of CNOT gates) is inserted
    if the block number is in the specified entanglement blocks (default: blocks 1, 4, and 7).

    The overall unitary is given by:
        U(x) = ∏_{j in entangle_blocks} [ (∏_{i in block j} R_{v(i)}(πx_i)) followed by U_ent^(j) ],
    where
        U_ent^(j) = ∏_{q=0}^{n_qubits-1} CNOT(q, (q+1) mod n_qubits).

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        theta_scale (float): Scaling factor for the rotation angles. Default is π.
        entangle_blocks (list): List of block numbers (1-indexed) after which an entanglement layer is applied.
                                Default is [1, 4, 7].
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = np.pi, entangle_blocks: list = None) -> None:
        """Initialize the Offset Shift Cyclic Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is π.
            entangle_blocks (list, optional): Block numbers (1-indexed) after which to insert an entanglement
                                              layer. Defaults to [1, 4, 7].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        self.entangle_blocks: list = entangle_blocks if entangle_blocks is not None else [1, 4, 7]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Offset Shift Cyclic Feature Map.
        
        The input vector x (typically of length 80) is divided into blocks of size n_qubits.
        For each feature i (with i starting at 1), the block index is computed as
            b = floor((i - 1) / n_qubits) + 1,
        and an offset δ = b - 1 is applied. The qubit assigned to feature i is then:
            q = (i + (b - 1)) mod n_qubits.
        The rotation gate is chosen from a cyclic sequence [RZ, RX, RY] with a phase shift:
            axis = [RZ, RX, RY][(((i - 1) + (b - 1)) mod 3)].
        Each rotation gate is applied with an angle θ = theta_scale * x[i - 1].
        After processing a complete block, if the block number b is in entangle_blocks,
        a ring of CNOT gates is applied across all qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (80,) or (n_qubits * block_count,).
        """
        total_features = x.shape[0]
        n_qubits = self.n_qubits
        
        # Determine the number of full blocks and any remainder (incomplete block)
        full_blocks = total_features // n_qubits
        remainder = total_features % n_qubits
        
        # Define the cyclic sequence of rotation gate operations
        axes = [qml.RZ, qml.RX, qml.RY]
        
        # Process each full block
        for b in range(1, full_blocks + 1):
            for j in range(1, n_qubits + 1):
                i = (b - 1) * n_qubits + j  # Feature index (1-indexed)
                block_offset = b - 1
                # Determine the qubit assignment based on offset shifting
                qubit = (i + block_offset) % n_qubits
                # Select the rotation axis with an additional phase shift based on the block
                axis_index = (((i - 1) + block_offset) % len(axes))
                rotation_op = axes[axis_index]
                angle = self.theta_scale * x[i - 1]
                rotation_op(phi=angle, wires=[qubit])
            
            # Insert entanglement layer after designated blocks
            if b in self.entangle_blocks:
                for q in range(n_qubits):
                    target = (q + 1) % n_qubits
                    qml.CNOT(wires=[q, target])
        
        # Process any remaining features in an incomplete block
        if remainder > 0:
            b = full_blocks + 1
            for j in range(1, remainder + 1):
                i = full_blocks * n_qubits + j
                block_offset = b - 1
                qubit = (i + block_offset) % n_qubits
                axis_index = (((i - 1) + block_offset) % len(axes))
                rotation_op = axes[axis_index]
                angle = self.theta_scale * x[i - 1]
                rotation_op(phi=angle, wires=[qubit])
            
            if b in self.entangle_blocks:
                for q in range(n_qubits):
                    target = (q + 1) % n_qubits
                    qml.CNOT(wires=[q, target])
