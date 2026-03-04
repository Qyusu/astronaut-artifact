import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FourBlockStandardSymmetricPalindromicFeatureMap(BaseFeatureMap):
    """4-Block Standard Symmetric Palindromic Feature Map.
    
    This feature map partitions an 80-dimensional PCA-reduced input vector into 4 non-overlapping blocks, each
    containing 20 features. For block b (b = 0, 1, 2, 3), the features with indices 20b to 20b+19 are processed
    as follows:
      1. Forward encoding: The first 10 features (indices 20b to 20b+9) are sequentially encoded using rotation
         gates. Each rotation gate applies an angle θ = 1.1 · π · x_i, with the rotation axis chosen cyclically
         from {RZ, RX, RY} based on i mod 3 (RZ for 0, RX for 1, and RY for 2). The qubit assignment is q = i mod 10.
      2. Local entanglement: A local entanglement layer is applied immediately after the forward encoding.
         This is implemented as a ring of CNOT gates connecting qubits 0 through 9 (i.e., for each qubit q, a
         CNOT gate is applied with target (q+1) mod 10).
      3. Reverse encoding: The remaining 10 features (indices 20b+10 to 20b+19) are encoded in reverse order,
         forming a palindromic structure. For an index j in the reverse half, the mirrored index is computed as
             r = 20b + 19 - (j - (20b + 10)) = 20b + 29 - j,
         and the rotation gate is applied on qubit (r mod 10) with angle θ = 1.1 · π · x_r and with the rotation
         axis chosen cyclically based on r mod 3.
      4. Global entanglement: Between blocks, a global entanglement layer (a ring of CNOT gates connecting qubits
         0 through 9) is applied to enhance inter-qubit correlations.
    
    The overall unitary is constructed as:
      U(x) = U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x) · U_global · U^(0)(x),
    where for each block b the block unitary is given by
      U^(b)(x) = U^(b)_reverse(x) · U_local · U^(b)_forward(x).

    The quantum kernel is defined as:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2.
    
    Attributes:
      n_qubits (int): Number of qubits. Default is 10.
      theta_scale (float): Scaling factor for rotation angles. Default is 1.1·π.
      n_blocks (int): Number of blocks. Fixed to 4.
      block_size (int): Number of features per block. Fixed to 20 (total features = 80).
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.1 * np.pi) -> None:
        """Initialize the 4-Block Standard Symmetric Palindromic Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.1 · π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        self.n_blocks: int = 4
        self.block_size: int = 20
        self.total_features: int = self.n_blocks * self.block_size  # should equal 80

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the 4-Block Standard Symmetric Palindromic Feature Map.
        
        The input vector x is expected to have 80 features. The circuit processes the input in 4 blocks.
        In each block b (b = 0, 1, 2, 3):
          1. Forward Encoding: For i from 20b to 20b+9, apply a rotation gate on qubit (i mod 10)
             with angle θ = theta_scale * x[i] and rotation axis determined by i mod 3
             (RZ for 0, RX for 1, RY for 2).
          2. Local Entanglement: Apply a ring of CNOT gates (for each qubit q, CNOT(q, (q+1) mod 10)).
          3. Reverse Encoding: For j from 20b+10 to 20b+19, compute the mirrored index r = 20b + 29 - j and
             apply a rotation gate on qubit (r mod 10) with angle θ = theta_scale * x[r] and rotation axis
             determined by r mod 3.
          4. Between blocks (for b < 3), apply a global entanglement layer (a ring of CNOT gates) to couple
             successive blocks.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}")

        # Process each of the 4 blocks sequentially
        for b in range(self.n_blocks):
            block_start = b * self.block_size
            
            # Forward Encoding: indices 20b to 20b+9
            for i in range(block_start, block_start + 10):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                if i % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif i % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
            
            # Local Entanglement: Ring of CNOT gates connecting qubits 0 through 9
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Reverse Encoding: indices 20b+10 to 20b+19 in reversed order
            for j in range(block_start + 10, block_start + 20):
                # Compute mirrored index: r = 20b + 29 - j
                r = block_start + 29 - j
                qubit = r % self.n_qubits
                angle = self.theta_scale * x[r]
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
            
            # Global Entanglement: Apply between blocks (except after the last block)
            if b < self.n_blocks - 1:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
