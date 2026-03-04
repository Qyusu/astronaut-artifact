import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed
from typing import List, Optional


class CorrelationOptimizedBlockMappingWithVaryingRotationOrders(BaseFeatureMap):
    """Correlation-Optimized Block Mapping with Varying Rotation Orders feature map class.

    In this design, the 80-dimensional PCA-reduced input is partitioned into blocks based on offline correlation analysis,
    so that each block captures complementary, non-redundant information. Each block is assigned to a dedicated qubit
    and encoded using a fixed, non-commuting sequence of eight rotations. The rotation sequence varies between qubits:
      - For odd-indexed qubits (1-indexed odd): the sequence is [RX, RY, RZ, RX, RY, RZ, RX, RY].
      - For even-indexed qubits (1-indexed even): the sequence is [RY, RX, RZ, RY, RX, RZ, RY, RX].
    Moreover, a precomputed permutation mapping (\pi_q) for each block reorders the block's features according to
    offline correlation analysis. Following the local encoding, an enhanced ladder entangler with supplemental links
    is applied to capture both immediate and semi-global correlations.

    The overall kernel is defined as:
      K(x, x') = |⟨0| U_E^(corr) (\otimes_{q=1}^{10} \prod_{i=1}^{8} R_{σ_q(i)}(2π x_{π_q(i)})) |0⟩|²,
    where U_E^(corr) is the enhanced entangler.
    """
    
    def __init__(self, n_qubits: int = 10, block_size: int = 8, scaling: float = 1.0,
                 permutation_mappings: Optional[List[List[int]]] = None) -> None:
        """Initialize the Correlation-Optimized Block Mapping with Varying Rotation Orders feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total number of features
                                          is n_qubits * block_size (default 80).
            scaling (float, optional): Scaling parameter s for the rotation angles. The rotation angle is computed as
                                         2π * s * x. Defaults to 1.0.
            permutation_mappings (Optional[List[List[int]]], optional): A list of permutation mappings, one for each qubit.
                                         Each mapping is a list of indices (of length block_size) that reorders the block's
                                         features based on offline correlation analysis. If not provided, the identity
                                         mapping is used for each block.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.block_size = block_size
        self.total_features = self.n_qubits * self.block_size
        self.scaling = 2 * np.pi * scaling
        
        if permutation_mappings is None:
            # Use the identity permutation for each block by default
            self.permutation_mappings = [list(range(block_size)) for _ in range(n_qubits)]
        else:
            if len(permutation_mappings) != n_qubits:
                raise ValueError(f"Expected permutation_mappings to have {n_qubits} elements, got {len(permutation_mappings)}.")
            for mapping in permutation_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each permutation mapping must have {block_size} elements.")
                if sorted(mapping) != list(range(block_size)):
                    raise ValueError(f"Each permutation mapping must be a permutation of 0 to {block_size - 1}.")
            self.permutation_mappings = permutation_mappings
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Correlation-Optimized Block Mapping with Varying Rotation Orders.
        
        The 80-dimensional input is partitioned into n_qubits blocks of block_size features each. For each qubit q,
        the block of features is reordered according to a precomputed permutation mapping, and then encoded using a
        fixed non-commuting rotation sequence. The rotation sequence used depends on whether the qubit (block) is
        odd-indexed or even-indexed (1-indexed):
          - If (q+1) is odd: [RX, RY, RZ, RX, RY, RZ, RX, RY]
          - If (q+1) is even: [RY, RX, RZ, RY, RX, RZ, RY, RX]
        Following the local encoding, an enhanced ladder entangler with supplemental links (e.g., connecting qubits q and q+2)
        is applied to entangle the qubits.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Stage 1: Local Block Encoding
        for q in range(self.n_qubits):
            block_start = q * self.block_size
            block = x[block_start : block_start + self.block_size]
            perm = self.permutation_mappings[q]
            
            # Determine rotation order based on the (1-indexed) qubit number
            if (q + 1) % 2 == 1:  # odd-indexed qubits (e.g., 1, 3, 5, ...)
                rotation_order = ['RX', 'RY', 'RZ', 'RX', 'RY', 'RZ', 'RX', 'RY']
            else:  # even-indexed qubits (e.g., 2, 4, 6, ...)
                rotation_order = ['RY', 'RX', 'RZ', 'RY', 'RX', 'RZ', 'RY', 'RX']
            
            # Apply the rotation sequence using the permutation mapping
            for i in range(self.block_size):
                # Get the permuted feature index for the i-th rotation
                permuted_index = perm[i]
                angle = self.scaling * block[permuted_index]
                if rotation_order[i] == 'RX':
                    qml.RX(phi=angle, wires=[q])
                elif rotation_order[i] == 'RY':
                    qml.RY(phi=angle, wires=[q])
                elif rotation_order[i] == 'RZ':
                    qml.RZ(phi=angle, wires=[q])
        
        # Stage 2: Enhanced Ladder Entangler with Supplemental Links
        # Apply standard ladder entanglement: connect each adjacent pair of qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # Apply supplemental entangling links: connect qubits that are separated by one intermediate qubit (q and q+2)
        for q in range(self.n_qubits - 2):
            qml.CNOT(wires=[q, q + 2])
