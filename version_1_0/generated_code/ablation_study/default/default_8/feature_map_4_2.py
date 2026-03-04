import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CoarseOverlapSymmetricFeatureMap(BaseFeatureMap):
    """Coarse Overlap Symmetric Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by grouping it into three overlapping
    blocks: Block A (features 0–39), Block B (features 20–59), and Block C (features 40–79). The overlapping
    ensures that boundary features are encoded multiple times to reinforce their representation.

    Within each block, the features are encoded using a symmetric (palindromic) scheme. Each block is split
    into two halves. In the first half, features are encoded sequentially using fixed rotation gates with
    rotation angles computed as θ = 1.1·π·x_i and rotation axes chosen cyclically according to [RZ, RX, RY]
    (based on i mod 3) on qubit q = i mod 10. A global entanglement layer is then applied, which is
    implemented as a ring of CNOT gates connecting qubits 0 through 9 in a cyclic fashion. Afterwards, the
    second half of the block is encoded by applying the same rotations in reverse order, yielding a palindromic
    structure that helps preserve information at the block edges.

    The overall unitary is given by the sequential product:

        U(x) = U_A(x) · U_B(x) · U_C(x)

    where each block unitary U_block(x) is defined as:

        U_block(x) = (Reverse Rotations) · U_ent · (Forward Rotations)

    with the entanglement layer:

        U_ent = ∏_{q=0}^{9} CNOT(q, (q+1) mod 10).

    Kernel:
        K(x,x') = |⟨0|U†(x)U(x')|0⟩|².

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        theta_scale (float): Scaling factor for rotation angles. Default is 1.1·π.
        blocks (list): List of tuples defining the overlapping blocks. Default is [(0, 39), (20, 59), (40, 79)].
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.1 * np.pi, blocks: list = None) -> None:
        """Initialize the Coarse Overlap Symmetric Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.1·π.
            blocks (list, optional): List of tuples specifying the start and end indices for each block.
                                     Defaults to [(0, 39), (20, 59), (40, 79)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        # Define overlapping blocks: Block A: features 0–39, Block B: features 20–59, Block C: features 40–79
        self.blocks: list = blocks if blocks is not None else [(0, 39), (20, 59), (40, 79)]
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Coarse Overlap Symmetric Feature Map.
        
        The input vector x is expected to have 80 features. It is partitioned into three overlapping blocks as follows:
            - Block A: indices 0 to 39
            - Block B: indices 20 to 59
            - Block C: indices 40 to 79
        Within each block, the encoding is performed in two parts:
            1. Forward encoding: For the first half of the block (from the block start to the midpoint - 1),
               each feature x_i is encoded on qubit q = i mod n_qubits using a rotation gate with angle
               θ = theta_scale * x_i. The rotation axis is chosen from the cyclic sequence: [RZ, RX, RY] based on i mod 3.
            2. A global entanglement layer is applied, implemented as a ring of CNOT gates connecting qubits 0 through n_qubits-1.
            3. Reverse encoding: For the second half (from the midpoint to the block end), the rotations are applied in reverse order.
        The overall unitary is constructed by sequentially applying the unitaries corresponding to Block A, Block B, and Block C.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}")
        
        # Define cyclic sequence of rotation gates
        axes = [qml.RZ, qml.RX, qml.RY]
        
        # Process each block sequentially
        for (start, end) in self.blocks:
            block_size = end - start + 1  # Number of features in the block
            mid = start + (block_size // 2)  # Midpoint for splitting the block
            
            # Forward encoding: Process first half in increasing order
            for i in range(start, mid):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                # Select rotation gate based on i mod 3
                rotation_op = axes[i % 3]
                rotation_op(phi=angle, wires=[qubit])
            
            # Global entanglement layer: Ring of CNOT gates
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Reverse encoding: Process second half in reverse order
            for i in reversed(range(mid, end + 1)):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                rotation_op = axes[i % 3]
                rotation_op(phi=angle, wires=[qubit])
