import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalBlockButterflyGlobalEntanglementWithQubitOffsetFeatureMap(BaseFeatureMap):
    """
    Hierarchical Block & Butterfly Global Entanglement with Qubit-Offset Feature Map.

    This feature map encodes an 80-dimensional input feature vector into a quantum state on n_qubits qubits.
    For a 10-qubit device, features are distributed in natural round-robin order, so that qubit q (q = 1,...,10) receives
    the features: x[q], x[q+10], ..., x[q+70].

    Each feature is encoded by a rotation gate with angle π · x. The rotation axis for each feature is determined in a cyclic
    fashion with a qubit-dependent offset. Specifically, for qubit q (using 1-indexing) and the j-th rotation (j = 0,...,7),
    the rotation axis is defined as:

        if (j + q) mod 3 = 1: apply RX
        if (j + q) mod 3 = 2: apply RY
        if (j + q) mod 3 = 0: apply RZ

    After the local rotation encoding, the circuit implements a local entanglement layer (a ring of CNOT gates) to capture
    nearest-neighbor correlations. Global entanglement is then achieved in two hierarchical stages:
      1. Block entanglement: The qubits are divided into two blocks (e.g., qubits 1–5 and 6–10) and each block is fully
         entangled using CZ gates (i.e., every pair of qubits within a block is connected).
      2. Butterfly entanglement: A butterfly-pattern entanglement layer interconnects the two blocks by pairing qubits from
         the first block with those from the second block in a reversed order.

    The overall circuit is given by:

        |Φ(x)⟩ = U_global^(butterfly) · U_global^(block) · U_local^(ring) · (⊗_{q=1}^{n_qubits} ∏_{k=0}^{7} R_{axis_q}(π · x_{q+10k})) |0⟩^(⊗ n_qubits)

    Note:
      - It is assumed that the input vector x is normalized to [0, 1] and that its length equals 8 * n_qubits.
      - For a standard 80-dimensional input, n_qubits should be set to 10.
    """

    def __init__(self, n_qubits: int, beta: float = np.pi) -> None:
        """Initialize the feature map with required hyperparameters.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits = 10.
            beta (float): Scaling factor for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta
        self.total_features: int = 8 * self.n_qubits  # Each qubit gets 8 features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Block & Butterfly Global Entanglement with Qubit-Offset feature map.

        The circuit consists of:
          1. Data Encoding:
             - Distribute the features in a round-robin fashion so that qubit q gets features: x[q], x[q+n_qubits], ..., x[q+7*n_qubits].
             - Apply a rotation gate for each feature with angle = beta * x, where beta is typically π.
             - The rotation axis is determined using a cyclic order with a qubit-dependent offset:
                   if ((j + q) mod 3) == 1: RX
                   if ((j + q) mod 3) == 2: RY
                   if ((j + q) mod 3) == 0: RZ
               (Here, q is taken as the 1-indexed qubit number and j is the rotation index [0,7]).
          
          2. Local Entanglement:
             - A ring of CNOT gates is applied connecting adjacent qubits in a cyclic manner.
          
          3. Global Entanglement:
             a. Block Entanglement:
                - Divide the qubits into two blocks (e.g., qubits 1–5 and 6–10) and fully entangle qubits within each block
                  using CZ gates (entangle every pair in a block).
             b. Butterfly Entanglement:
                - Interconnect the two blocks using a butterfly-pattern CZ entangler by pairing qubits from the first block
                  with those from the second block in reversed order.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,). Expected to be normalized to [0, 1].
        """
        # Validate input dimensions
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features, but got {x.shape[0]}")
        
        # Ensure features are within [0,1]
        x = np.clip(x, 0.0, 1.0)
        
        # ---- Data Encoding ----
        # Each qubit q (0-indexed) corresponds to qubit (q+1) in the design formula.
        for q in range(self.n_qubits):
            for j in range(8):
                feature_index = q + self.n_qubits * j
                angle = self.beta * x[feature_index]
                # Compute rotation axis with a qubit-dependent offset (q+1 used for 1-indexing)
                mod_val = ((j) + (q + 1)) % 3
                if mod_val == 1:
                    qml.RX(phi=angle, wires=[q])
                elif mod_val == 2:
                    qml.RY(phi=angle, wires=[q])
                else:  # mod_val == 0
                    qml.RZ(phi=angle, wires=[q])
        
        # ---- Local Entanglement: Ring of CNOT Gates ----
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # ---- Global Entanglement ----
        # a. Block Entanglement: Divide qubits into two blocks
        block_size = self.n_qubits // 2
        block1 = list(range(block_size))
        block2 = list(range(block_size, self.n_qubits))
        
        # Fully entangle qubits within block1 using CZ gates
        for i in range(len(block1)):
            for j in range(i + 1, len(block1)):
                qml.CZ(wires=[block1[i], block1[j]])
        
        # Fully entangle qubits within block2 using CZ gates
        for i in range(len(block2)):
            for j in range(i + 1, len(block2)):
                qml.CZ(wires=[block2[i], block2[j]])
        
        # b. Butterfly Entanglement: Connect the two blocks in a butterfly pattern
        # Pair each qubit in block1 with a corresponding qubit in block2 in reversed order
        for i in range(len(block1)):
            qml.CZ(wires=[block1[i], block2[len(block2) - 1 - i]])
