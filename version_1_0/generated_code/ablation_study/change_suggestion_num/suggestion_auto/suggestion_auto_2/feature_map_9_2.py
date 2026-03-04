import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridContiguousInterleavedBlockQubitOffsetFeatureMap(BaseFeatureMap):
    """Hybrid Contiguous-Interleaved with Block Global Entanglement and Qubit-Offset Feature Map.
    
    This feature map encodes an 80-dimensional input into a quantum state on n_qubits qubits.
    The input is split into two segments. The first 40 features, which preserve the natural ordering
    from PCA, are assigned contiguously so that each qubit receives 4 sequential features. The remaining
    40 features are allocated by a round-robin interleaving strategy so that each qubit also receives 4
    dispersed features. 
    
    For each qubit, a total of 8 rotation gates are applied. Each rotation is of the form R(β · x) with
    β set to π (by default), and the rotation axis is chosen from a fixed cyclic pattern (Rx, Ry, Rz) but
    with a qubit-dependent offset. In particular, for a given qubit q (where q is 1-indexed) and the m-th
    rotation gate (m = 1, …, 8), the rotation axis is determined by the rule:
      • if ((m + q) mod 3) == 1, apply RX
      • if ((m + q) mod 3) == 2, apply RY
      • if ((m + q) mod 3) == 0, apply RZ
    
    After data encoding, a local entanglement layer is applied using a ring of CNOT gates connecting
    adjacent qubits. Global entanglement is then achieved by splitting the qubits into two blocks:
    within each block, a complete graph of CZ gates is used to fully entangle the qubits, and an
    additional CZ gate between representative qubits (one from each block) ensures long-range mixing.
    
    Note:
      – The input feature vector x is assumed to be normalized to the range [0, 1].
      – For an 80-dimensional input, n_qubits should be 10 (yielding 8 rotations per qubit).
    """
    
    def __init__(self, n_qubits: int, beta: float = np.pi) -> None:
        """Initialize the Hybrid Contiguous-Interleaved with Block Global Entanglement and Qubit-Offset Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta (float): Scaling factor for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta
        
        # Each qubit receives 4 contiguous and 4 round-robin features, so total features = 8 * n_qubits.
        self.total_features: int = 8 * n_qubits
        self.contiguous_count: int = 4  # number of contiguous features per qubit
        self.round_robin_count: int = 4  # number of round-robin features per qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Contiguous-Interleaved with Block Global Entanglement and Qubit-Offset feature map.
        
        The circuit is constructed in three parts:
          1. Data Encoding:
             - Contiguous Segment: For each qubit q, assign 4 sequential features from the first segment of x:
               x[4*q] to x[4*q+3].
             - Round-Robin Segment: For each qubit q, assign 4 dispersed features from the second segment of x:
               x[4*n_qubits + q + n_qubits*j] for j = 0, 1, 2, 3.
             - Each feature is embedded via a rotation R(β·x) where the rotation axis is determined by
               (m + (q+1)) mod 3 (with m the 1-indexed gate count on that qubit), according to:
                 • RX if ((m + (q+1)) mod 3) == 1
                 • RY if ((m + (q+1)) mod 3) == 2
                 • RZ if ((m + (q+1)) mod 3) == 0
          2. Local Entanglement:
             - A ring of CNOT gates connects adjacent qubits, with the last qubit connected back to the first.
          3. Global Entanglement (Block Entanglement):
             - The qubits are divided into two blocks. Within each block, a complete graph of CZ gates
               fully entangles the qubits. Additionally, a CZ gate between representative qubits (the first
               qubit of each block) links the blocks.
        
        Args:
            x (np.ndarray): Input feature vector of shape (total_features,). Expected to be normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features, but got {x.shape[0]}")
        
        # Ensure feature values are within [0, 1]
        x = np.clip(x, 0.0, 1.0)
        
        # Data Encoding for each qubit
        for qubit in range(self.n_qubits):
            # --- Contiguous Features ---
            # Each qubit gets 4 contiguous features from the first segment
            for j in range(self.contiguous_count):
                feature_index = qubit * self.contiguous_count + j
                angle = self.beta * x[feature_index]
                # Gate index for contiguous part (1-indexed)
                gate_index = j + 1
                # Determine rotation axis with qubit offset (using 1-indexed qubit number)
                rotation_selector = (gate_index + (qubit + 1)) % 3
                if rotation_selector == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif rotation_selector == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:  # rotation_selector == 0
                    qml.RZ(phi=angle, wires=[qubit])

            # --- Round-Robin Features ---
            # Starting index for the round-robin segment
            start_index = self.n_qubits * self.contiguous_count
            # Each qubit gets 4 dispersed features from this segment
            for j in range(self.round_robin_count):
                feature_index = start_index + qubit + self.n_qubits * j
                angle = self.beta * x[feature_index]
                # Gate index for round-robin part (continues from contiguous part)
                gate_index = self.contiguous_count + j + 1
                rotation_selector = (gate_index + (qubit + 1)) % 3
                if rotation_selector == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif rotation_selector == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:  # rotation_selector == 0
                    qml.RZ(phi=angle, wires=[qubit])
        
        # --- Local Entanglement: Ring of CNOT Gates ---
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # --- Global Entanglement: Block Entanglement ---
        # Divide the qubits into two blocks
        block_size = self.n_qubits // 2
        block1 = list(range(block_size))
        block2 = list(range(block_size, self.n_qubits))
        
        # Within each block, apply a complete graph of CZ gates
        for block in [block1, block2]:
            for i in range(len(block)):
                for j in range(i + 1, len(block)):
                    qml.CZ(wires=[block[i], block[j]])
        
        # Additional CZ connection between representative qubits (first qubit of each block)
        if block1 and block2:
            qml.CZ(wires=[block1[0], block2[0]])
