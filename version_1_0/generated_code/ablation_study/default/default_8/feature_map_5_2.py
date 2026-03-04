import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SymmetricFixedBlockFeatureMap(BaseFeatureMap):
    """Symmetric Fixed-Block Feature Map.
    
    This feature map partitions an 80-dimensional input vector into 4 equal non-overlapping blocks,
    each containing 20 features. Within each block (indexed by b = 0, 1, 2, 3), the encoding is performed in a
    palindromic (symmetric) fashion. The first half of the block (features 20b to 20b+9) is processed in forward order
    using rotation gates with angles computed as θ = 1.1·π·x, where the rotation axis is chosen cyclically according
    to the rule: Rz if (i mod 3) == 0; Rx if (i mod 3) == 1; and Ry if (i mod 3) == 2, with the qubit assignment
    given by q = i mod 10.
    
    A local entanglement layer is inserted between the two halves of each block in the form of a ring of CNOT gates
    (i.e., for each qubit q, applying CNOT with target (q+1) mod 10). In the second (reversed) half, the rotations are
    applied in the opposite order to achieve mirror symmetry. Furthermore, between successive blocks a global entanglement
    layer (also a ring of CNOT gates) is applied to enhance inter-block correlations.
    
    The overall unitary is constructed as:
      U(x) = U_block^(3)(x) · U_global · U_block^(2)(x) · U_global · U_block^(1)(x) · U_global · U_block^(0)(x),
    where each block unitary is defined by its forward rotations, a local entanglement, and reverse rotations.
    
    Kernel:
      K(x, x') = |⟨0| U†(x) U(x') |0⟩|².
    
    Attributes:
      n_qubits (int): Number of qubits. Default is 10.
      theta_scale (float): Scaling factor for rotation angles. Default is 1.1·π.
      n_blocks (int): Number of blocks. Fixed to 4.
      block_size (int): Number of features per block. Fixed to 20 (total features = 80).
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.1 * np.pi, n_blocks: int = 4, block_size: int = 20) -> None:
        """Initialize the Symmetric Fixed-Block Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.1·π.
            n_blocks (int, optional): Number of blocks. Fixed to 4 for an 80-dimensional input. Default is 4.
            block_size (int, optional): Number of features per block. Fixed to 20 (total features = 80). Default is 20.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.theta_scale = theta_scale
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.half_block = block_size // 2  # Each block is split into two halves of 10 features each
        self.total_features = self.n_blocks * self.block_size  # Should be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Symmetric Fixed-Block Feature Map.
        
        The input vector x is expected to have 80 features. For each block b (b = 0, 1, 2, 3):
          1. Forward encoding: For j = 0,...,9 compute index i_f = 20*b + j, and apply a rotation gate on qubit (i_f mod 10)
             with angle θ = theta_scale * x[i_f] and rotation axis determined by i_f mod 3 (RZ, RX, RY).
          2. Local entanglement: Apply a ring of CNOT gates across the n_qubits.
          3. Reverse encoding: For j = 0,...,9, compute the mirrored index i_r = 20*b + 10 + (9 - j), and apply the corresponding rotation
             on qubit (i_r mod 10).
          4. Between blocks (except after the final block), apply a global entanglement layer (a ring of CNOT gates).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}")

        # Define the cyclic sequence of rotation gate operations
        rotation_axes = [qml.RZ, qml.RX, qml.RY]

        # Process each block in sequence (block 0 is applied first, then block 1, etc.)
        for b in range(self.n_blocks):
            block_start = b * self.block_size
            
            # --- Forward Encoding ---
            # Process the first half of the block: indices block_start to block_start + half_block - 1
            for j in range(self.half_block):
                i_forward = block_start + j
                qubit = i_forward % self.n_qubits
                angle = self.theta_scale * x[i_forward]
                # Select rotation gate based on i_forward mod 3
                axis_index = i_forward % 3
                rotation_gate = rotation_axes[axis_index]
                rotation_gate(phi=angle, wires=[qubit])
            
            # --- Local Entanglement Layer ---
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # --- Reverse Encoding ---
            # Process the second half in reverse order: for j=0,...,9, mirrored index i_reverse = block_start + half_block + ( (half_block - 1) - j )
            for j in range(self.half_block):
                i_reverse = block_start + self.half_block + ((self.half_block - 1) - j)
                qubit = i_reverse % self.n_qubits
                angle = self.theta_scale * x[i_reverse]
                axis_index = i_reverse % 3
                rotation_gate = rotation_axes[axis_index]
                rotation_gate(phi=angle, wires=[qubit])
            
            # --- Global Entanglement Layer Between Blocks ---
            # Apply global entanglement after each block except the last one
            if b < self.n_blocks - 1:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
