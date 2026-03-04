import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedIntraLayerPairwiseAndBridgeEntanglementBiaxialMap(BaseFeatureMap):
    """Interleaved Intra-Layer Pairwise and Bridge Entanglement Biaxial Map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 features are uniformly divided into 4 layers (each containing 20 features). In each layer, the encoding is
    performed in a two-stage process with interleaved entanglement operations:
      1. First, each qubit (0 to 9) undergoes an RX rotation with an angle equal to π times its corresponding
         feature from the first half of the layer (features indexed 20*l to 20*l+9, where l is the layer index).
      2. Immediately after, pairwise entanglement is introduced by applying CZ gates on adjacent qubit pairs
         from the set P = {0,2,4,6,8} (i.e. CZ between qubit 0 and 1, 2 and 3, 4 and 5, 6 and 7, and 8 and 9).
      3. Next, each qubit receives an Ry rotation with an angle equal to π times its corresponding feature
         from the second half of the layer (features indexed 20*l+10 to 20*l+19).
      4. Finally, a bridging entanglement stage is applied by executing CZ gates between selected qubits across
         the previously entangled pairs. For example, bridging CZ gates are applied between qubit 1 and 2,
         between qubit 3 and 4, between qubit 5 and 6, and between qubit 7 and 8.

    This dual entanglement strategy helps capture both fine-grained local interactions and broader intra-layer
    correlations, yielding a quantum kernel defined as
          K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 4) -> None:
        """Initialize the Interleaved Intra-Layer Pairwise and Bridge Entanglement Biaxial Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            num_layers (int): Number of layers (default: 4, yielding an 80-dimensional feature representation).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Intra-Layer Pairwise and Bridge Entanglement Biaxial Map.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features (from index 20*l to 20*l+19).
          2. For each qubit j in [0, ..., 9], apply an RX rotation with angle = π * x[20*l + j].
          3. Apply pairwise entanglement by applying CZ gates between qubit pairs (q0,q1), (q2,q3),
             (q4,q5), (q6,q7), and (q8,q9).
          4. For each qubit j in [0, ..., 9], apply an RY rotation with angle = π * x[20*l + j + 10].
          5. Apply bridging entanglement by executing CZ gates between qubit pairs (q1,q2), (q3,q4),
             (q5,q6), and (q7,q8).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: if x is not within [0, 1], normalize it
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Stage 1: Apply RX rotations on each qubit using the first half of the layer's features
            for qubit in range(self.n_qubits):
                angle_rx = np.pi * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            
            # Stage 2: Apply pairwise entanglement (local entanglement) using CZ gates
            for p in [0, 2, 4, 6, 8]:
                qml.CZ(wires=[p, p + 1])
            
            # Stage 3: Apply RY rotations on each qubit using the second half of the layer's features
            for qubit in range(self.n_qubits):
                angle_ry = np.pi * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Stage 4: Apply bridging entanglement to integrate the locally entangled pairs
            # Here, we apply CZ gates between qubit pairs (q1,q2), (q3,q4), (q5,q6), and (q7,q8)
            bridging_pairs = [(1, 2), (3, 4), (5, 6), (7, 8)]
            for (q_a, q_b) in bridging_pairs:
                qml.CZ(wires=[q_a, q_b])
