import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FiveBlockSymmetricPalindromicFeatureMap(BaseFeatureMap):
    """5-Block Symmetric Palindromic Feature Map with Adjusted Scaling.

    This feature map partitions an 80-dimensional PCA-reduced input vector into five equal blocks, each containing 16 features.
    For each block b (b = 0,...,4), features with indices 16b to 16b+15 are processed as follows:
      1. Forward encoding: The first 8 features (indices 16b to 16b+7) are encoded sequentially using fixed rotation gates.
         Each rotation gate uses an angle computed as θ = 1.15 · π · x_i and a rotation axis chosen cyclically according to
         the rule: Rz if (i mod 3 == 0), Rx if (i mod 3 == 1), and Ry if (i mod 3 == 2). The qubit assignment is given by
         q = i mod 10.
      2. Local entanglement: A ring of CNOT gates is then applied over all 10 qubits (CNOT(q, (q+1) mod 10)) to enhance intra-block correlations.
      3. Reverse encoding: The second half of the block (indices 16b+8 to 16b+15) is processed in reversed order.
         For each feature index i in the reverse half, the effective (mirrored) index is computed as r = 16b + 23 - i.
         The rotation is then applied on qubit (r mod 10) with angle θ = 1.15 · π · x_r and rotation axis chosen cyclically based on r mod 3.
      4. Global entanglement: After each block, a global entanglement layer in the form of a ring of CNOT gates
         (again, connecting qubits 0 to 9 cyclically) is applied to couple blocks and further promote inter-qubit correlations.

    Overall, the unitary is constructed as:
      U(x) = ∏_{b=0}^{4} [ U_reverse^(b)(x) · U_local · U_forward^(b)(x) · U_global ]
    where U_forward^(b)(x) and U_reverse^(b)(x) are the forward and reversed encoding unitaries for block b, and
    U_local and U_global are the local and global entanglement layers respectively.

    Kernel:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|².

    Attributes:
      n_qubits (int): Number of qubits. Default is 10.
      theta_scale (float): Scaling factor for rotation angles. Default is 1.15·π.
      n_blocks (int): Number of blocks. Fixed to 5 for an 80-dimensional input.
      block_size (int): Number of features per block. Fixed to 16.
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.15 * np.pi, n_blocks: int = 5, block_size: int = 16) -> None:
        """Initialize the 5-Block Symmetric Palindromic Feature Map with Adjusted Scaling.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.15 * π.
            n_blocks (int, optional): Number of blocks. Fixed to 5 for an 80-dimensional input. Default is 5.
            block_size (int, optional): Number of features per block. Fixed to 16 (total features = 80). Default is 16.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        self.n_blocks: int = n_blocks
        self.block_size: int = block_size
        self.total_features: int = self.n_blocks * self.block_size  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the 5-Block Symmetric Palindromic Feature Map with Adjusted Scaling.
        
        The input vector x is expected to have 80 features. For each block b (b = 0,...,4):
          1. Forward Encoding: For indices i from 16b to 16b+7, apply a rotation gate on qubit (i mod n_qubits)
             with angle θ = theta_scale * x[i]. The rotation axis is chosen cyclically based on i mod 3 (RZ, RX, RY).
          2. Local Entanglement: Apply a ring of CNOT gates across all qubits (for each q, CNOT(q, (q+1) mod n_qubits)).
          3. Reverse Encoding: For indices i from 16b+8 to 16b+15, compute the mirrored index r = 16b + 23 - i,
             and apply a rotation gate on qubit (r mod n_qubits) with angle θ = theta_scale * x[r] and the rotation
             axis chosen cyclically based on r mod 3.
          4. Global Entanglement: Apply a ring of CNOT gates across all qubits to couple the block with subsequent blocks.
        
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
            # Process first half: indices from block_start to block_start+7
            for i in range(block_start, block_start + 8):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                axis_index = i % 3
                rotation_gate = rotation_axes[axis_index]
                rotation_gate(phi=angle, wires=[qubit])
            
            # --- Local Entanglement Layer ---
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # --- Reverse Encoding ---
            # Process second half in reverse order using mirrored indices
            for i in range(block_start + 8, block_start + self.block_size):
                # Compute the mirrored index r = (block_start + 23 - i)
                r = block_start + 23 - i
                qubit = r % self.n_qubits
                angle = self.theta_scale * x[r]
                axis_index = r % 3
                rotation_gate = rotation_axes[axis_index]
                rotation_gate(phi=angle, wires=[qubit])
            
            # --- Global Entanglement Layer ---
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
