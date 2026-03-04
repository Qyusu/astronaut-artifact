import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedIntraLayerRingEntanglementBiaxialMap(BaseFeatureMap):
    """Interleaved Intra-Layer Ring Entanglement Biaxial Map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 input features are uniformly divided into 4 layers, each contributing 20 features. In each layer, the encoding
    is performed in two sequential stages with interleaved entanglement steps:
      1. Each qubit undergoes an RX rotation, with the rotation angle set to π times its corresponding feature
         from the first half of the layer (features indexed from 20*l to 20*l+9 for layer l).
      2. A full ring entanglement is applied by executing CZ gates connecting each qubit with its neighbor in a
         closed loop (i.e. each qubit j is entangled with qubit (j+1) mod 10).
      3. Additionally, a secondary micro-entanglement is applied via pairwise CZ gates on fixed adjacent qubit pairs
         from the set {0, 2, 4, 6, 8} (i.e. CZ(q0,q1), CZ(q2,q3), CZ(q4,q5), CZ(q6,q7), CZ(q8,q9)).
      4. Finally, each qubit undergoes an RY rotation, with the rotation angle set to π times its corresponding feature
         from the second half of the layer (features indexed from 20*l+10 to 20*l+19).

    The overall unitary for each layer is thus given by (using right-to-left operator ordering):
        U^(l)(x) = (⊗_{j=0}^{9} R_y(π · x_{20l+j+10})) · E_pair^(l) · E_ring^(l) · (⊗_{j=0}^{9} R_x(π · x_{20l+j}))
    with
        E_ring^(l) = ∏_{j=0}^{9} CZ(q_j, q_{(j+1) mod 10})
        E_pair^(l) = ∏_{j ∈ {0,2,4,6,8}} CZ(q_j, q_{j+1})
    and the quantum kernel is defined as
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - scaling_factor (float): Scaling factor for rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, yielding 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Interleaved Intra-Layer Ring Entanglement Biaxial Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Intra-Layer Ring Entanglement Biaxial Map.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x (indices 20*l to 20*l+19).
          2. For each qubit j (0 ≤ j < 10), apply an RX rotation with angle = scaling_factor * x[20*l + j].
          3. Apply full ring entanglement within the layer by executing CZ gates connecting each qubit j with qubit ((j+1) mod n_qubits).
          4. Apply secondary pairwise (micro) entanglement by applying CZ gates on qubit pairs (q0,q1), (q2,q3),
             (q4,q5), (q6,q7), and (q8,q9).
          5. For each qubit j (0 ≤ j < 10), apply an RY rotation with angle = scaling_factor * x[20*l + 10 + j].

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: ensure features are scaled to [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_idx = layer * self.n_qubits * 2
            # Stage 1: Apply RX rotations using the first 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_idx + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            
            # Stage 2: Apply full ring entanglement (E_ring) within the layer
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Stage 3: Apply secondary pairwise (micro) entanglement (E_pair) on adjacent fixed qubit pairs
            for p in [0, 2, 4, 6, 8]:
                qml.CZ(wires=[p, p + 1])
            
            # Stage 4: Apply RY rotations using the second 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_idx + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
