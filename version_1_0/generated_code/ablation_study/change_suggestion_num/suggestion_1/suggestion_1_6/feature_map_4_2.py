import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Alternating Permutation-Enhanced Global CPHASE Feature Map.

    This feature map partitions an 80-dimensional (for a 10-qubit device and 8 layers) input into 8 sequential layers,
    each containing 10 features. For each layer, a fixed permutation is applied to the feature indices to diversify
    the encoding. Then, each qubit is rotated using a triple rotation sequence with an order that alternates by layer:
      - Odd layers (1st, 3rd, etc.): rotations are applied in the order R_Z, R_X, R_Y.
      - Even layers (2nd, 4th, etc.): rotations are applied in the order R_Y, R_Z, R_X.
    The rotation angles are given by π multiplied by the (permuted) feature value, ensuring a linear and non‐trainable
    encoding.

    Following the rotations in each layer, a local entanglement is applied using a circular arrangement of CPHASE gates
    (each qubit is entangled with its neighbour, with the last qubit wrapping around to the first), fostering intra-layer
    interactions. Finally, a global entanglement layer is applied that connects every pair of qubits with a CPHASE gate,
    integrating information across all qubits.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, entangle_phase: float = np.pi) -> None:
        """Initialize the Alternating Permutation-Enhanced Global CPHASE Feature Map.

        Args:
            n_qubits (int): Number of qubits. For execution on a 10-qubit simulator, this should be 10.
            n_layers (int, optional): Number of layers. Default is 8 (yielding 8*10=80 features).
            scale (float, optional): Scale factor for rotation angles (each rotation angle = scale * feature_value). Default is π.
            entangle_phase (float, optional): Phase angle for the CPHASE entanglement gates. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale
        self.entangle_phase: float = entangle_phase

        # Precompute fixed permutations for each layer to reorder feature indices.
        # Each permutation is a fixed reordering of the indices [0, 1, ..., n_qubits-1].
        self.permutations = []
        for layer in range(self.n_layers):
            # Using a fixed seed based on the layer index for reproducibility
            rng = np.random.RandomState(seed=layer)
            perm = rng.permutation(self.n_qubits)
            self.permutations.append(perm)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Permutation-Enhanced Global CPHASE Feature Map.

        The input x (of shape (n_layers * n_qubits,)) is partitioned into n_layers groups. For each layer:
          1. A fixed permutation is applied to reorder the 10 features.
          2. Each qubit is rotated using a triple rotation sequence with an order that alternates by layer:
             - Odd layers: R_Z -> R_X -> R_Y
             - Even layers: R_Y -> R_Z -> R_X
             with each rotation applied with an angle = scale * (permuted feature value).
          3. A local circular entanglement is created by applying CPHASE gates in a ring (each qubit is connected to its neighbor,
             with the last qubit connected to the first).
        After processing all layers, a global entanglement is applied by connecting every pair of qubits with a CPHASE gate.

        Args:
            x (np.ndarray): Input data with shape (n_layers * n_qubits,). For a 10-qubit device and 8 layers, x must have 80 features.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            # Extract the features for the current layer
            layer_features = x[start_idx:end_idx]
            
            # Apply the fixed permutation for this layer
            perm = self.permutations[layer]
            permuted_features = layer_features[perm]
            
            # Determine the rotation order based on the layer index (1-indexed):
            # Odd layers (1st, 3rd, ...) use: R_Z -> R_X -> R_Y
            # Even layers (2nd, 4th, ...) use: R_Y -> R_Z -> R_X
            is_odd_layer = ((layer + 1) % 2) == 1
            
            # Apply the triple rotations for each qubit using the permuted feature values
            for qubit in range(self.n_qubits):
                angle = self.scale * permuted_features[qubit]
                if is_odd_layer:
                    qml.RZ(phi=angle, wires=qubit)
                    qml.RX(phi=angle, wires=qubit)
                    qml.RY(phi=angle, wires=qubit)
                else:
                    qml.RY(phi=angle, wires=qubit)
                    qml.RZ(phi=angle, wires=qubit)
                    qml.RX(phi=angle, wires=qubit)
            
            # Apply local entanglement within this layer using a circular arrangement of CPHASE gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits  # Makes the entanglement circular
                qml.ControlledPhaseShift(phi=self.entangle_phase, wires=[qubit, next_qubit])
        
        # Apply global entanglement: all-to-all CPHASE gates among qubits
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.entangle_phase, wires=[i, j])
