import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OptimizedDualEntanglementMapWithParallelizedSecondaryLayer(BaseFeatureMap):
    """Optimized Dual-Entanglement Map with Parallelized Secondary Layer.

    This feature map partitions an 80-dimensional normalized input into eight distinct blocks. Each block is
    encoded into a 10-qubit circuit (assuming n_qubits=10) by applying the following operations in sequence:
      1. For every qubit in the block, apply an R_Z gate followed by an R_X gate with rotation angles set to π
         times the corresponding feature value, thereby creating a deterministic linear encoding of the data.
      2. Apply a reversed cyclic entanglement, where each qubit j is entangled via a CNOT gate with qubit (j-1) mod 10.
      3. Apply a secondary layer of next-nearest neighbor entanglement in a parallelized fashion. 
         In this layer, the next-nearest neighbor CNOT gates (from each qubit j to qubit (j-2) mod 10) are partitioned
         into color groups that can be executed concurrently, reducing gate overhead and noise accumulation.

    The next-nearest neighbor edges are partitioned by considering even- and odd-indexed qubits separately. In a 10-qubit
    circuit the even-indexed qubits form a cycle of length 5 and similarly for odd-indexed qubits. Using a 3-color
    edge-coloring of these cycles, the secondary entanglement is implemented in three parallel sublayers as follows:
      Even cycle (qubits 0,2,4,6,8):
         Color 0: CNOT(0,8) and CNOT(4,2)
         Color 1: CNOT(2,0) and CNOT(6,4)
         Color 2: CNOT(8,6)
      Odd cycle (qubits 1,3,5,7,9):
         Color 0: CNOT(1,9) and CNOT(5,3)
         Color 1: CNOT(3,1) and CNOT(7,5)
         Color 2: CNOT(9,7)

    The overall unitary for each block is given by:
      Φ(x) = ∏ [ (⊗ᵩ₍ⱼ₌₀₎⁹ R_Z(π x₍block*10+j₎) R_X(π x₍block*10+j₎)) · U_rev · U_nn^parallel ],
    where U_rev applies a reversed cyclic entanglement and U_nn^parallel implements the next-nearest neighbor entanglement in
    three parallel sublayers.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the Optimized Dual-Entanglement Map with Parallelized Secondary Layer.

        Args:
            n_qubits (int): Number of qubits in the circuit. For an 80-dimensional feature vector divided into blocks,
                            this should evenly divide 80. This implementation is optimized for n_qubits = 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # For an 80-dimensional feature vector, determine the number of layers (blocks).
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided by {self.n_qubits} qubits.")
        self.n_layers: int = 80 // self.n_qubits  # Expected to be 8 for n_qubits=10
        
        # This feature map is designed for a 10-qubit circuit
        if self.n_qubits != 10:
            raise ValueError("OptimizedDualEntanglementMapWithParallelizedSecondaryLayer is optimized for 10 qubits.")
        
        # Pre-define the color partitioning for the parallelized next-nearest neighbor entanglement.
        # Even-indexed qubits (forming a cycle: 0,2,4,6,8):
        #   Color 0: (0,8) and (4,2)
        #   Color 1: (2,0) and (6,4)
        #   Color 2: (8,6)
        self.even_colors = {
            0: [(0, 8), (4, 2)],
            1: [(2, 0), (6, 4)],
            2: [(8, 6)]
        }
        
        # Odd-indexed qubits (forming a cycle: 1,3,5,7,9):
        #   Color 0: (1,9) and (5,3)
        #   Color 1: (3,1) and (7,5)
        #   Color 2: (9,7)
        self.odd_colors = {
            0: [(1, 9), (5, 3)],
            1: [(3, 1), (7, 5)],
            2: [(9, 7)]
        }

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Dual-Entanglement Map with Parallelized Secondary Layer.

        The circuit is built in blocks (layers), where each block encodes 10 features into a 10-qubit circuit:
          1. Single-qubit rotations: For each qubit j in the block, apply R_Z(π * x) followed by R_X(π * x),
             where the angle is determined by the corresponding feature value.
          2. Reversed cyclic entanglement: For each qubit j, apply CNOT with control qubit j and target qubit (j-1) mod 10.
          3. Parallelized next-nearest neighbor entanglement: The next-nearest neighbor entanglement gates
             (CNOT from qubit j to qubit (j-2) mod 10) are partitioned into three sublayers based on a precomputed
             3-coloring of the even and odd cycles. In each sublayer, the CNOT gates within that color group are
             applied concurrently.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features: int = self.n_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, but got {x.shape[0]}")

        # Process each block (layer) independently
        for layer in range(self.n_layers):
            # Step 1: Apply single-qubit rotations for encoding
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = np.pi * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])

            # Step 2: Apply reversed cyclic entanglement (nearest-neighbor interactions)
            for j in range(self.n_qubits):
                target: int = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Step 3: Apply parallelized next-nearest neighbor entanglement in 3 sublayers
            for color in range(3):
                # Even-indexed qubits parallel entanglement for the current color group
                for (ctrl, tgt) in self.even_colors[color]:
                    qml.CNOT(wires=[ctrl, tgt])
                # Odd-indexed qubits parallel entanglement for the current color group
                for (ctrl, tgt) in self.odd_colors[color]:
                    qml.CNOT(wires=[ctrl, tgt])
