import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class SelectiveSkipFinalGlobalConsolidationRYFeatureMap(BaseFeatureMap):
    """
    Selective Skip & Final Global Consolidation RY Feature Map.

    This feature map divides the 80-dimensional PCA-reduced features into 8 layers, where each layer
    is mapped onto a 10-qubit subcircuit. In each layer:
      1. Each of the 10 features is encoded using a single-qubit RY rotation (angle = π * feature).
      2. A cyclic CZ entanglement is applied connecting qubits i and (i+1) modulo 10.
      3. A fixed cross-group CZ entanglement is applied using the pairing set S = {(1,6), (2,7), (3,8), (4,9), (5,10)}
         which corresponds to {(0,5), (1,6), (2,7), (3,8), (4,9)} in 0-indexed notation.
      4. In designated layers (selective skip layers), additional skip connections are introduced as CZ gates
         between qubits i and (i+2) modulo 10, enhancing longer-range connectivity.
    After processing all layers sequentially on the same 10-qubit register, a final global entanglement stage
    connects a representative qubit from each layer (using the first 8 wires) with all-to-all CZ entanglement.

    Note:
        - The circuit is built for a fixed 10-qubit simulator (n_qubits=10) and expects exactly 80 features.
        - The input data is assumed to be preprocessed and ordered appropriately prior to encoding.

    Formula:
        U(x) = [∏ₗ₌₀⁷ { (⊗₍ᵢ₌₁₎¹⁰ R_Y(π x₍₁₀ₗ₊ᵢ₎)) · (∏₍ᵢ₌₁₎¹⁰ CZ₍ᵢ, (i mod 10)+1₎) · (∏₍(j,k)∈S₎ CZ₍ⱼ,ₖ₎) · δ₍ₗ∈L₎ (∏₍ᵢ₌₁₎¹⁰ CZ₍ᵢ, ((i+2) mod 10)₎) } ] · (∏₁≤ₐ<b≤8 CZ₍ₐ, b₎)

    Args:
        n_qubits (int): Number of qubits (should be 10 for the simulator).
        reps (int, optional): Number of layers (each layer encodes 10 features). Defaults to 8 (yielding 80 features).
        selective_skip_layers (set, optional): Set of layer indices where selective skip connections are applied.
             Defaults to {3, 4} (using 0-indexing).
    """

    def __init__(self, n_qubits: int, reps: int = 8, selective_skip_layers: set = None) -> None:
        """Initialize the Selective Skip & Final Global Consolidation RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of layers. Defaults to 8.
            selective_skip_layers (set, optional): Layers where skip connections are added. Defaults to {3, 4}.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * self.n_qubits  # Total number of features, expected to be 80 for n_qubits=10

        # Set of layers (0-indexed) where selective skip connections (CZ between qubits i and (i+2)%n_qubits) are applied
        if selective_skip_layers is None:
            self.selective_skip_layers = {3, 4}
        else:
            self.selective_skip_layers = selective_skip_layers

        # Fixed cross-group entanglement pairing set S (in 0-indexed notation):
        # Original S = {(1,6), (2,7), (3,8), (4,9), (5,10)} becomes {(0,5), (1,6), (2,7), (3,8), (4,9)}
        self.cross_group_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

        # Final Global Entanglement: Use the first 'reps' wires (if available) as representatives for each layer.
        # For a 10-qubit simulator and reps=8, we use wires 0 through 7.
        self.global_rep_wires = list(range(min(self.reps, self.n_qubits)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Selective Skip & Final Global Consolidation RY Feature Map.

        The input vector, of shape (80,), is split sequentially into 8 layers with 10 features each. For each layer:
          1. Encode the 10 features using RY gates (angle = π * x_feature) on a 10-qubit register.
          2. Apply cyclic CZ entanglement (connecting qubit i to (i+1) modulo 10).
          3. Apply fixed cross-group CZ entanglement using predefined pairing set.
          4. For layers in the designated selective skip set, add additional CZ skip connections between qubits i and (i+2) modulo 10.
        Finally, a global entanglement stage interconnects the representative qubits from each layer via an all-to-all
        CZ configuration.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Process each layer sequentially
        for layer in range(self.reps):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            # Extract features for the current layer; input is assumed to be ordered appropriately
            layer_features = x[start_idx:end_idx]

            # 1. Data Encoding: Apply RY rotations for each qubit
            for qubit in range(self.n_qubits):
                angle = np.pi * float(layer_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Cyclic Entanglement: Connect qubit i with (i+1) mod n_qubits
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Fixed Cross-Group Entanglement: Apply CZ gates for predefined pairing set S
            for (wire_a, wire_b) in self.cross_group_pairs:
                qml.CZ(wires=[wire_a, wire_b])

            # 4. Selective Skip Connections: Only for designated layers, apply CZ between qubit i and (i+2) mod n_qubits
            if layer in self.selective_skip_layers:
                for qubit in range(self.n_qubits):
                    skip_wire = (qubit + 2) % self.n_qubits
                    qml.CZ(wires=[qubit, skip_wire])

        # Final Global Consolidation: Connect representative qubits from each layer via all-to-all CZ entanglement
        num_reps = len(self.global_rep_wires)
        for i in range(num_reps):
            for j in range(i + 1, num_reps):
                qml.CZ(wires=[self.global_rep_wires[i], self.global_rep_wires[j]])
