import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class Overlapping4BlockPalindromicFeatureMapWith105Scaling(BaseFeatureMap):
    """Overlapping 4-Block Palindromic Feature Map with 1.05 Scaling.

    This feature map partitions an 80-dimensional input vector into 4 overlapping blocks using a block size of 23
    features with an overlap of 4 features between consecutive blocks. The blocks are defined as follows:
      - Block 1: indices 0 to 22
      - Block 2: indices 19 to 41
      - Block 3: indices 38 to 60
      - Block 4: indices 57 to 79
    Within each block, the encoding is performed in a palindromic manner. The first half of the block (the first
    floor(L/2) features, where L is the block length, here floor(23/2)=11) is processed in forward order using
    rotation gates with angles computed as θ = 1.05 · π · x_i and rotation axes selected cyclically based on
    i mod 3 (using RZ when i mod 3 = 0, RX when i mod 3 = 1, and RY when i mod 3 = 2), with qubit assignment
    q = i mod 10. A local entanglement layer (a ring of CNOT gates connecting qubits 0 through 9) is applied
    immediately after the forward encoding. The second half of the block is then encoded in reverse order,
    achieved by mapping each index i in the second half to a mirrored index
       r = s_b + L - 1 - (i - (s_b + floor(L/2)))
    where s_b is the block's starting index and L is the block length (23 in this case).
    Between blocks, a unified global entanglement layer (again implemented as a ring of CNOT gates connecting
    qubits 0 through 9) is inserted to couple the blocks.

    The quantum kernel is defined as:
      K(x,x') = |⟨0|U†(x)U(x')|0⟩|².
    
    Attributes:
      n_qubits (int): Number of qubits. Default is 10.
      theta_scale (float): Scaling factor for rotation angles. Default is 1.05 · π.
      blocks (list): List of tuples defining the block boundaries. Default is [(0, 22), (19, 41), (38, 60), (57, 79)].
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.05 * np.pi, blocks: list = None) -> None:
        """Initialize the Overlapping 4-Block Palindromic Feature Map with 1.05 Scaling.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.05 · π.
            blocks (list, optional): List of tuples specifying the start and end indices (inclusive) for each block.
                                     Defaults to [(0, 22), (19, 41), (38, 60), (57, 79)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.theta_scale = theta_scale
        # Define overlapping blocks with block size 23 and overlap of 4 features
        self.blocks = blocks if blocks is not None else [(0, 22), (19, 41), (38, 60), (57, 79)]
        self.expected_features = 80  # The input vector should have 80 features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping 4-Block Palindromic Feature Map with 1.05 Scaling.
        
        The input vector x is expected to have 80 features. For each block defined in self.blocks:
          1. Compute the block length L = end - start + 1 (should be 23).
          2. Determine the forward encoding range using floor(L/2) (i.e., first 11 features).
          3. For indices i in the forward part [s, s + floor(L/2) - 1], apply a rotation gate on qubit (i mod n_qubits)
             with angle θ = theta_scale * x[i] and rotation axis chosen cyclically:
                 - RZ if i mod 3 == 0
                 - RX if i mod 3 == 1
                 - RY if i mod 3 == 2
          4. Apply a local entanglement layer: a ring of CNOT gates connecting qubits 0 through n_qubits-1.
          5. For the reverse encoding, for each index i in [s + floor(L/2), end], compute the mirrored index
                 r = s + (L - 1) - (i - (s + floor(L/2)))
             and apply the corresponding rotation gate on qubit (r mod n_qubits) with angle θ = theta_scale * x[r]
             and rotation axis based on r mod 3.
          6. After each block (except the last), apply a global entanglement layer (a ring of CNOT gates)
             to connect the blocks.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input data must have {self.expected_features} features, but got {x.shape[0]}")
        
        # Define the cyclic sequence of rotation gate operations
        rotation_axes = [qml.RZ, qml.RX, qml.RY]
        
        # Process each block in order
        for idx, (start, end) in enumerate(self.blocks):
            L = end - start + 1  # Block length (should be 23)
            forward_len = L // 2  # floor division, for L=23 this is 11
            
            # Forward Encoding: Process indices from start to start+forward_len-1
            for i in range(start, start + forward_len):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                axis_index = i % 3
                # Apply the corresponding rotation gate
                rotation_axes[axis_index](phi=angle, wires=[qubit])
            
            # Local Entanglement Layer (ring of CNOT gates across all qubits)
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Reverse Encoding: Process indices from start+forward_len to end
            for i in range(start + forward_len, end + 1):
                # Compute mirrored index: r = start + (L - 1) - (i - (start + forward_len))
                r = start + L - 1 - (i - (start + forward_len))
                qubit = r % self.n_qubits
                angle = self.theta_scale * x[r]
                axis_index = r % 3
                rotation_axes[axis_index](phi=angle, wires=[qubit])
            
            # Global Entanglement Layer: Apply after each block except the last one
            if idx < len(self.blocks) - 1:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
