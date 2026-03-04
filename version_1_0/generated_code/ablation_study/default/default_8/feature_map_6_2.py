import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SymmetricFixedBlockFeatureMapWithPairwiseIntraBlockEntanglement(BaseFeatureMap):
    """Symmetric Fixed-Block Feature Map with Pairwise Intra-Block Entanglement.

    This feature map partitions an 80-dimensional input vector into 4 equal blocks (each with 20 features).
    For each block b (b = 0, 1, 2, 3), features with indices 20b to 20b+19 are processed in a symmetric, palindromic manner:
      1. Forward encoding: For indices i from 20b to 20b+9, a rotation gate is applied on qubit q = i mod 10 with angle 
         θ = 1.05 · π · x[i] and a rotation axis chosen cyclically (Rz if i mod 3 = 0, Rx if i mod 3 = 1, Ry if i mod 3 = 2).
      2. Local intra-block entanglement: A pairwise entanglement is applied by executing CNOT gates on qubit pairs
         (q, q+5) for q = 0, 1, 2, 3, 4.
      3. Reverse encoding: For indices i from 20b+10 to 20b+19, the rotations are applied in reverse order. For each such index,
         a mirrored index r is computed as r = 20b + 29 - i, and a rotation gate is applied on qubit (r mod 10) with angle 
         θ = 1.05 · π · x[r] and rotation axis chosen cyclically based on r mod 3.
      4. Global entanglement: After processing the block, a global entanglement layer is applied as a ring of CNOT gates
         connecting qubits 0 through 9 (i.e. for each q, a CNOT is applied with target (q+1) mod 10) to couple blocks.

    The overall unitary is constructed as:
      U(x) = ∏_{b=0}^{3} [ U_reverse^(b)(x) · U_pair · U_forward^(b)(x) · U_global ],
    where U_forward^(b)(x) and U_reverse^(b)(x) are the forward and reversed encoding unitaries for block b,
    U_pair is the pairwise intra-block entanglement, and U_global is the global entanglement layer applied between blocks.

    Kernel:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|².

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        theta_scale (float): Scaling factor for rotation angles. Default is 1.05 · π.
        n_blocks (int): Number of blocks. Fixed to 4 (total features = 80).
        block_size (int): Number of features per block. Fixed to 20.
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.05 * np.pi, n_blocks: int = 4, block_size: int = 20) -> None:
        """Initialize the Symmetric Fixed-Block Feature Map with Pairwise Intra-Block Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.05 · π.
            n_blocks (int, optional): Number of blocks. Fixed to 4 for an 80-dimensional input. Default is 4.
            block_size (int, optional): Number of features per block. Fixed to 20. Default is 20.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.theta_scale = theta_scale
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = self.n_blocks * self.block_size  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Symmetric Fixed-Block Feature Map with Pairwise Intra-Block Entanglement.
        
        The input vector x should have 80 features. For each block b (b = 0, 1, 2, 3):
          1. Forward Encoding: For indices i from 20b to 20b+9, apply a rotation gate on qubit q = i mod n_qubits with 
             angle θ = theta_scale * x[i] and rotation axis selected cyclically based on i mod 3.
          2. Pairwise Intra-Block Entanglement: Apply CNOT gates for qubit pairs (q, q+5) for q = 0,1,2,3,4.
          3. Reverse Encoding: For indices i from 20b+10 to 20b+19, compute the mirrored index r = 20b + 29 - i, and apply a
             rotation gate on qubit (r mod n_qubits) with angle θ = theta_scale * x[r] and rotation axis chosen cyclically
             based on r mod 3.
          4. Global Entanglement: After processing each block, apply a ring of CNOT gates (for q in 0,...,9, CNOT(q, (q+1) mod n_qubits))
             to couple the blocks.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}")
        
        # Define the cyclic sequence of rotation gate operations
        rotation_axes = [qml.RZ, qml.RX, qml.RY]
        
        # Process each block sequentially
        for b in range(self.n_blocks):
            block_start = b * self.block_size
            
            # --- Forward Encoding ---
            # Process features 20b to 20b+9 (forward sequence)
            for i in range(block_start, block_start + 10):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                axis_index = i % 3
                rotation_gate = rotation_axes[axis_index]
                rotation_gate(phi=angle, wires=[qubit])
            
            # --- Pairwise Intra-Block Entanglement ---
            # Entangle qubits 0-4 with their counterparts (q, q+5)
            for q in range(5):
                qml.CNOT(wires=[q, q + 5])
            
            # --- Reverse Encoding ---
            # Process features 20b+10 to 20b+19 in reverse order using mirrored indices
            for i in range(block_start + 10, block_start + self.block_size):
                r = block_start + 29 - i  # Mirrored index: maps 20b+10 -> 20b+19, ..., 20b+19 -> 20b+10
                qubit = r % self.n_qubits
                angle = self.theta_scale * x[r]
                axis_index = r % 3
                rotation_gate = rotation_axes[axis_index]
                rotation_gate(phi=angle, wires=[qubit])
            
            # --- Global Entanglement Layer ---
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
