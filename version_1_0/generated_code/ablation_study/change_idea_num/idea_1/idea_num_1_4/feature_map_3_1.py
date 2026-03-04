import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class TriCyclicCrossEntangledMap(BaseFeatureMap):
    """
    Tri-Cyclic Cross-Entangled Map feature map.

    This feature map encodes an 80-dimensional normalized input into a quantum circuit on a given number of qubits
    (default 10). The input is divided into 8 layers with 10 features each. For each layer l (1-indexed):
      - A rotation gate is applied on every qubit with an angle c_l * 2π * x, where c_l is a predetermined, layer-specific scaling factor.
      - The rotation basis is chosen cyclically according to:
             R_y if l mod 3 = 1,
             R_z if l mod 3 = 2,
             R_x if l mod 3 = 0.
      - An intra-layer entanglement block is applied:
             For odd layers (l odd): a ring (cyclic) entanglement using CNOT gates (qubit i -> qubit (i+1) mod n_qubits).
             For even layers (l even): a fully connected bipartite entanglement by splitting the qubits into two groups
             and applying CNOT gates between every qubit in the first group and every qubit in the second group.
      - A cross-layer entanglement block is inserted between successive layers (for l = 1 to 7) using fixed controlled-phase gates
        (with a fixed phase) to mimic correlations between layers. Here, for each qubit i, a ControlledPhaseShift gate with phase
        cross_phase is applied between qubit i and qubit ((i+2) mod n_qubits) as a simple approximation of inter-layer coupling.

    The final state |Φ(x)⟩ is used to compute the kernel K(x,x') = |⟨Φ(x)|Φ(x')⟩|² for QSVM classification.

    Hyperparameters:
      n_qubits      : Number of qubits (default = 10).
      n_layers      : Number of layers (default = 8; total features = 80, 10 per layer).
      scaling_factors: List of layer-specific scaling factors c_l. If not provided, defaults to 1.0 for each layer.
      cross_phase   : Fixed phase angle for cross-layer entanglement (default = π/4).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scaling_factors: Optional[List[float]] = None,
                 cross_phase: float = np.pi/4) -> None:
        """Initialize the Tri-Cyclic Cross-Entangled Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers. Each layer encodes 10 features, so total features should be n_layers * 10.
            scaling_factors (Optional[List[float]]): A list of scaling factors for each layer. If None, defaults to [1.0]*n_layers.
            cross_phase (float): Fixed phase used in cross-layer controlled-phase gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        if scaling_factors is None:
            self.scaling_factors: List[float] = [1.0] * n_layers
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"scaling_factors must have length equal to n_layers ({n_layers})")
            self.scaling_factors = scaling_factors
        self.cross_phase: float = cross_phase
        self.features_per_layer: int = 10  # Each layer encodes 10 features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Tri-Cyclic Cross-Entangled Map feature map.

        The input x is an 80-dimensional vector (obtained via PCA) partitioned into 8 layers. For each layer:
          1. Apply a rotation gate to each qubit with an angle = c_l * 2π * x, using a cyclic rotation axis:
             - R_y if (layer index mod 3 == 1)
             - R_z if (layer index mod 3 == 2)
             - R_x if (layer index mod 3 == 0)
          2. Apply an intra-layer entanglement block:
             - If the layer is odd (1-indexed): ring entanglement using CNOT gates (i -> (i+1) mod n_qubits).
             - If the layer is even (1-indexed): fully connected bipartite entanglement by splitting qubits into two groups
               (first half and second half) and applying CNOT gates between each pair from different groups.
          3. If not the last layer, apply a cross-layer entanglement block by using fixed ControlledPhaseShift gates
             with a predetermined phase to mimic inter-layer correlations.

        Args:
            x (np.ndarray): Input data vector of shape (n_layers * features_per_layer,), i.e., (80,).
        """
        expected_features = self.n_layers * self.features_per_layer
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, got {x.shape[0]} instead.")

        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            # Determine the rotation axis based on the layer number using 1-indexing
            layer_index = layer + 1
            if layer_index % 3 == 1:
                rotation_gate = qml.RY
            elif layer_index % 3 == 2:
                rotation_gate = qml.RZ
            else:  # layer_index % 3 == 0
                rotation_gate = qml.RX

            # Apply the rotation layer for each qubit
            for qubit in range(self.n_qubits):
                angle = self.scaling_factors[layer] * 2 * np.pi * x[start_idx + qubit]
                rotation_gate(phi=angle, wires=[qubit])

            # Intra-layer entanglement block
            if layer_index % 2 == 1:  
                # For odd layers, apply ring (cyclic) entanglement using CNOT gates
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            else:
                # For even layers, apply fully connected bipartite entanglement
                group1 = list(range(0, self.n_qubits // 2))
                group2 = list(range(self.n_qubits // 2, self.n_qubits))
                for a in group1:
                    for b in group2:
                        qml.CNOT(wires=[a, b])

            # Cross-layer entanglement block: apply between current and next layer (if not the last layer)
            if layer < self.n_layers - 1:
                # For each qubit, apply a fixed ControlledPhaseShift gate with phase = cross_phase.
                # Here, we choose to couple qubit i with qubit (i+2) mod n_qubits as an approximation.
                for i in range(self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cross_phase, wires=[i, (i + 2) % self.n_qubits])
