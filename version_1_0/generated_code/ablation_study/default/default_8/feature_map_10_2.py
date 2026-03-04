import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockSpecificScalingOverlapFeatureMap(BaseFeatureMap):
    """Block-Specific Scaling Overlap Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input vector into 4 overlapping blocks with a 4-feature overlap.
    The blocks are defined as follows:
      • Block 1: indices 0 to 23 (scaling factor c₁ = 1.00)
      • Block 2: indices 20 to 43 (scaling factor c₂ = 1.05)
      • Block 3: indices 40 to 63 (scaling factor c₃ = 1.10)
      • Block 4: indices 60 to 79 (scaling factor c₄ = 1.00)

    Within each block b, with start index s_b and length L_b, the block is split into two halves:
      - The forward segment covers indices from s_b to s_b + ⌊L_b/2⌋ - 1
      - The reverse segment covers indices from s_b + L_b - 1 down to s_b + ⌊L_b/2⌋
    In each segment, every feature i is encoded with a rotation gate with angle θᵢ = c_b · π · xᵢ, where the scaling factor c_b is
    block-specific. The rotation axis is chosen cyclically using:
      • qml.RZ if i mod 3 == 0
      • qml.RX if i mod 3 == 1
      • qml.RY if i mod 3 == 2
    and the feature is applied to qubit q = i mod 10.

    A local entanglement layer is inserted between the forward and reverse segments of each block
    (a ring of CNOT gates connecting qubits 0 through 9). Between blocks, a global entanglement layer (a similar CNOT ring)
    is applied. The overall unitary is constructed as:

      U(x) = U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x),

    where for each block b the block unitary is

      U^(b)(x) = U_reverse^(b)(x) · U_local^(b)(x) · U_forward^(b)(x).

    The quantum kernel is given by:

      K(x,x') = |⟨0|U†(x)U(x')|0⟩|².

    Attributes:
      n_qubits (int): The number of qubits (default is 10).
      blocks (list of tuples): Each tuple defines a block as (start_index, end_index, scaling_factor).
                                 Defaults to [(0, 23, 1.00), (20, 43, 1.05), (40, 63, 1.10), (60, 79, 1.00)].
    """

    def __init__(self, n_qubits: int = 10, blocks: list = None) -> None:
        """Initialize the Block-Specific Scaling Overlap Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            blocks (list, optional): List of tuples (start, end, scaling_factor) for each block.
                If None, defaults to [(0, 23, 1.00), (20, 43, 1.05), (40, 63, 1.10), (60, 79, 1.00)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks = blocks if blocks is not None else [(0, 23, 1.00), (20, 43, 1.05), (40, 63, 1.10), (60, 79, 1.00)]
        self.expected_features: int = 80

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Block-Specific Scaling Overlap Feature Map.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input data must have {self.expected_features} features, but got {x.shape[0]}")
        
        # Define helper function for applying rotation gates
        def apply_rotation(i: int, scale: float) -> None:
            angle = scale * np.pi * x[i]
            qubit = i % self.n_qubits
            mod_val = i % 3
            if mod_val == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif mod_val == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])
        
        # Define local entanglement layer (ring of CNOT gates) function
        def local_entanglement() -> None:
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
        
        # Define global entanglement layer function
        def global_entanglement() -> None:
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
        
        # Process blocks in reverse order to match the overall unitary ordering:
        # U(x) = U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x)
        block_list = list(reversed(self.blocks))
        num_blocks = len(block_list)
        
        for idx, (start, end, c) in enumerate(block_list):
            L = end - start + 1
            half = L // 2  # Forward segment length
            
            # Forward segment: indices from start to start+half-1
            for i in range(start, start + half):
                apply_rotation(i, c)
            
            # Insert local entanglement within the block
            local_entanglement()
            
            # Reverse segment: indices from start+L-1 down to start+half
            for i in range(start + L - 1, start + half - 1, -1):
                apply_rotation(i, c)
            
            # Insert global entanglement layer between blocks (except after the last block)
            if idx < num_blocks - 1:
                global_entanglement()
