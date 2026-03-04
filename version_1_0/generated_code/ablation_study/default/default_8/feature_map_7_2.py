import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FourBlockSimplifiedPalindromicFeatureMapWithUnifiedGlobalRing(BaseFeatureMap):
    """4-Block Simplified Palindromic Feature Map with Unified Global Ring.

    This feature map partitions an 80-dimensional PCA-reduced input vector into 4 non-overlapping blocks,
    each containing 20 features. For each block b (b = 0, 1, 2, 3), the features with indices 20b to 20b+19 are
    processed in a palindromic manner: the first 10 features are encoded in sequential (forward) order using
    rotation gates with angles θ = 1.1 · π · x and rotation axes chosen cyclically based on the feature index
    modulo 3 (RZ if i mod 3 = 0, RX if i mod 3 = 1, and RY if i mod 3 = 2), with qubit assignment q = i mod 10.
    The remaining 10 features of the block are then encoded in reverse order, by mirroring the indices.
    Between successive blocks, a unified global entanglement layer is inserted, implemented as a ring of
    CNOT gates connecting qubits 0 through 9 (i.e., for each q, a CNOT is applied with target (q+1) mod 10).
    
    The block unitary for block b is defined as:
      U^(b)(x) = U^(b)_reverse(x) · U^(b)_forward(x),
    where
      U^(b)_forward(x) = ∏[i = 20b to 20b+9] R_{v(i)}(θ_i),
      U^(b)_reverse(x) = ∏[i = 20b+10 to 20b+19] R_{v(20b+19 - (i - (20b+10)))}(θ_{20b+19 - (i - (20b+10))}).

    The overall unitary is constructed as:
      U(x) = U^(0)(x) → U_global → U^(1)(x) → U_global → U^(2)(x) → U_global → U^(3)(x),
    where the global entanglement layer is defined as:
      U_global = ∏[q=0 to 9] CNOT(q, (q+1) mod 10).

    Kernel:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|².

    Note: The feature values x are assumed to be pre-normalized.
    
    Attributes:
      n_qubits (int): Number of qubits. Default is 10.
      theta_scale (float): Scaling factor for rotation angles. Default is 1.1 * π.
      n_blocks (int): Number of blocks. Fixed to 4.
      block_size (int): Number of features per block. Fixed to 20 (total features = 80).
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.1 * np.pi) -> None:
        """Initialize the 4-Block Simplified Palindromic Feature Map with Unified Global Ring.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.1 * π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.theta_scale = theta_scale
        self.n_blocks = 4
        self.block_size = 20
        self.total_features = self.n_blocks * self.block_size  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the 4-Block Simplified Palindromic Feature Map with Unified Global Ring.
        
        The input vector x must have 80 features. The circuit is constructed by processing 4 blocks sequentially.
        For each block b (b = 0, 1, 2, 3):
          1. Forward Encoding: For each feature index i from 20b to 20b+9, apply a rotation gate on qubit (i mod n_qubits)
             with angle θ = theta_scale * x[i] and a rotation axis determined by i mod 3 (RZ if i mod 3 = 0, RX if i mod 3 = 1,
             RY if i mod 3 = 2).
          2. Reverse Encoding: For each feature index i from 20b+10 to 20b+19, compute the mirrored index r as:
                 r = 20b + 29 - i,
             and apply a rotation gate on qubit (r mod n_qubits) with angle θ = theta_scale * x[r] and rotation axis
             determined by r mod 3.
          3. Between blocks (i.e., after blocks 0, 1, and 2), apply the global entanglement layer, which is a ring
             of CNOT gates connecting qubits 0 through 9 (for each q, apply CNOT on wires [q, (q+1) mod n_qubits]).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}")

        # Process each block sequentially
        for b in range(self.n_blocks):
            block_start = b * self.block_size
            
            # Forward Encoding: Process features 20b to 20b+9
            for i in range(block_start, block_start + 10):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                if i % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif i % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
            
            # Reverse Encoding: Process features 20b+10 to 20b+19 in reversed (mirrored) order
            for i in range(block_start + 10, block_start + 20):
                # Compute the mirrored index: r = 20b + 29 - i
                r = block_start + 29 - i
                qubit = r % self.n_qubits
                angle = self.theta_scale * x[r]
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
            
            # Global Entanglement: Apply a global ring of CNOT gates between blocks (except after the last block)
            if b < self.n_blocks - 1:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
