import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StandardCyclicFeatureMap(BaseFeatureMap):
    """Standard Cyclic Feature Map.
    
    This feature map implements a straightforward modulo assignment for embedding an 80-dimensional
    PCA-reduced input. Each of the 80 features is embedded via a fixed rotation gate with rotation
    angle θ = π * x_i. The qubit assignment is determined by q = i mod 10 (with 10 qubits), ensuring that each
    qubit receives exactly 8 features. The rotation axis is selected cyclically according to i mod 3 using the sequence:
      - Rz if i mod 3 = 0
      - Rx if i mod 3 = 1
      - Ry if i mod 3 = 2
    
    The 80 features are partitioned into 8 blocks, where Block j (j = 1,...,8) contains features with indices
    10*(j-1) to 10*(j-1)+9. Ring entanglement layers, implemented as a cycle of CNOT gates connecting qubits 0 to 9,
    are inserted after Block 1, Block 4, and Block 7 to enhance inter-qubit correlations.
    
    The overall unitary implemented is:
      U(x) = U_8(x) · U_ent · U_7(x) · U_6(x) · U_5(x) · U_ent · U_4(x) · U_3(x) · U_2(x) · U_ent · U_1(x)
    where U_j(x) is the product of rotation gates for features in Block j and
      U_ent = ∏_{q=0}^{9} CNOT(q, (q+1) mod 10).
    
    Kernel: K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    
    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        theta_scale (float): Scaling factor for rotation angles. Default is π.
        entangle_blocks (list): List of block numbers (1-indexed) after which to insert an entanglement layer. 
                                  Default is [1, 4, 7].
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = np.pi, entangle_blocks: list = None) -> None:
        """Initialize the Standard Cyclic Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is π.
            entangle_blocks (list, optional): Block numbers (1-indexed) after which to insert an entanglement layer.
                                              Defaults to [1, 4, 7].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        self.entangle_blocks: list = entangle_blocks if entangle_blocks is not None else [1, 4, 7]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Standard Cyclic Feature Map.
        
        The input vector x is expected to have 80 dimensions. The features are partitioned into 8 blocks of 10 features
        each. For each feature with index i (0 ≤ i < 80):
            - The rotation angle is computed as θ = theta_scale * x[i] (with theta_scale defaulting to π).
            - The rotation gate is chosen as follows:
                * Use qml.RZ if i mod 3 = 0
                * Use qml.RX if i mod 3 = 1
                * Use qml.RY if i mod 3 = 2
            - The qubit assignment is given by q = i mod n_qubits.
        
        After processing each block, an entanglement layer (a ring of CNOT gates) is inserted after Block 1, Block 4, and Block 7.
        The entanglement layer applies, for each qubit q, a CNOT gate with target (q+1) mod n_qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features: int = 80
        num_blocks: int = 8
        block_size: int = 10  # each block contains 10 features
        
        if x.shape[0] != total_features:
            raise ValueError(f"Input data must have {total_features} features, but got {x.shape[0]}")
        
        # Process each block in sequential order (blocks are 1-indexed for entanglement placement)
        for block in range(num_blocks):
            # For block j (1-indexed), features indices from block*block_size to block*block_size + block_size - 1
            block_start: int = block * block_size
            block_end: int = block_start + block_size
            
            for i in range(block_start, block_end):
                # Determine qubit assignment: q = i mod n_qubits
                qubit: int = i % self.n_qubits
                
                # Determine rotation angle: θ = theta_scale * x[i]
                angle: float = self.theta_scale * x[i]
                
                # Choose rotation axis based on i mod 3
                mod_val: int = i % 3
                if mod_val == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif mod_val == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:  # mod_val == 2
                    qml.RY(phi=angle, wires=[qubit])
            
            # Insert ring entanglement layer after designated blocks
            # Blocks are counted from 1 to 8, so if (block + 1) is in entangle_blocks, add entanglement
            if (block + 1) in self.entangle_blocks:
                for q in range(self.n_qubits):
                    target: int = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
