import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line
from typing import List, Optional, Tuple


class HybridBlockReconfigurationWithSelectiveSupplementalEntanglement(BaseFeatureMap):
    """Hybrid Block Reconfiguration with Selective Supplemental Entanglement feature map class.

    This feature map first reconfigures the grouping of the 80-dimensional PCA-reduced input using offline analysis
    to form blocks that best represent the inherent data structure. Each optimally selected block is assigned to a
    dedicated qubit in a 10-qubit system. On each qubit, an alternating non-commuting rotation sequence is applied:
      - For the first four rotations, the order is: RX, RY, RZ, RX
      - For the subsequent four rotations, the order is: RZ, RX, RY, RZ
    The rotation angles are given by 2π multiplied by the corresponding normalized input feature.

    After local encoding, a ladder entangler is applied. This comprises a standard ladder of adjacent-qubit entanglement
    (via CNOT gates) and is augmented with selective supplemental links between qubits whose associated blocks
    display high interdependence (as determined by offline separability metrics). The overall quantum kernel is
    computed as
         K(x,x') = |⟨0| U†(x') U(x) |0⟩|².

    The mapping function ψ₍q₎ for block q can be supplied to reorder the features within the block based on
    offline correlation analysis. If no mapping is provided, the identity mapping is used.

    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 block_size: int = 8, 
                 scaling: float = 1.0, 
                 psi_mappings: Optional[List[List[int]]] = None, 
                 selective_links: Optional[List[Tuple[int, int]]] = None) -> None:
        """Initialize the Hybrid Block Reconfiguration with Selective Supplemental Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total input dimension is
                                          n_qubits * block_size (default 80).
            scaling (float, optional): Scaling parameter s for rotation angles. Each angle is computed as 2π * s * x.
                                         Defaults to 1.0.
            psi_mappings (Optional[List[List[int]]], optional): A list of permutation mappings (one per qubit) that
                                         reorder the block's features. Each mapping must be a permutation of
                                         [0, ..., block_size-1]. If not provided, the identity mapping is used.
            selective_links (Optional[List[Tuple[int, int]]], optional): A list of tuples specifying supplemental
                                         entangling links (as pairs of qubit indices) to be applied in addition
                                         to standard ladder entanglement. If not provided, a default set
                                         is used: [(0,2), (2,4), (4,6), (6,8)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = self.n_qubits * self.block_size
        self.scaling: float = 2 * np.pi * scaling  # Effective scaling factor

        # Initialize the psi mappings for each block
        if psi_mappings is None:
            # Default to identity mapping for each qubit/block
            self.psi_mappings = [list(range(block_size)) for _ in range(n_qubits)]
        else:
            if len(psi_mappings) != n_qubits:
                raise ValueError(f"Expected psi_mappings to have {n_qubits} elements, got {len(psi_mappings)}.")
            for mapping in psi_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each mapping must have {block_size} elements.")
                if sorted(mapping) != list(range(block_size)):
                    raise ValueError(f"Each mapping must be a permutation of 0 to {block_size - 1}.")
            self.psi_mappings = psi_mappings

        # Initialize selective supplemental entangling links
        if selective_links is None:
            # Default supplemental links connecting qubits separated by one intermediate qubit
            self.selective_links = [(0, 2), (2, 4), (4, 6), (6, 8)]
        else:
            self.selective_links = selective_links

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Block Reconfiguration with Selective Supplemental Entanglement.
        
        The 80-dimensional input is partitioned into n_qubits blocks of block_size features each. For each qubit q:
          1. The block is reordered according to the mapping ψ₍q₎.
          2. An alternating non-commuting rotation sequence is applied:
               - For i = 1 to 4: use the sequence [RX, RY, RZ, RX]
               - For i = 5 to 8: use the sequence [RZ, RX, RY, RZ]
             Each rotation angle is computed as 2π * scaling * (feature value).
        Following the local encoding, a ladder entangler is applied by connecting adjacent qubits. Then, selective
        supplemental entangling links (as specified by self.selective_links) are added to capture semi-global correlations.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Stage 1: Local Block Encoding
        # Define rotation sequences for the two halves of the block
        first_sequence = ['RX', 'RY', 'RZ', 'RX']
        second_sequence = ['RZ', 'RX', 'RY', 'RZ']
        
        for q in range(self.n_qubits):
            block_start = q * self.block_size
            block = x[block_start: block_start + self.block_size]
            # Reorder the block using the mapping function psi for qubit q
            psi = self.psi_mappings[q]
            reordered_block = [block[idx] for idx in psi]
            
            # Apply rotations for the first four features
            for i in range(4):
                angle = self.scaling * reordered_block[i]
                if first_sequence[i] == 'RX':
                    qml.RX(phi=angle, wires=[q])
                elif first_sequence[i] == 'RY':
                    qml.RY(phi=angle, wires=[q])
                elif first_sequence[i] == 'RZ':
                    qml.RZ(phi=angle, wires=[q])
            
            # Apply rotations for the next four features
            for i in range(4, 8):
                angle = self.scaling * reordered_block[i]
                if second_sequence[i - 4] == 'RX':
                    qml.RX(phi=angle, wires=[q])
                elif second_sequence[i - 4] == 'RY':
                    qml.RY(phi=angle, wires=[q])
                elif second_sequence[i - 4] == 'RZ':
                    qml.RZ(phi=angle, wires=[q])
        
        # Stage 2: Ladder Entanglement
        # Standard ladder entangler: connect each adjacent pair of qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # Apply selective supplemental entangling links based on block interdependence
        for (q1, q2) in self.selective_links:
            qml.CNOT(wires=[q1, q2])
