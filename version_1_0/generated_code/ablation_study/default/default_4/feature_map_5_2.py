import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TreeGlobalEntanglementFeatureMapWithRefinedAdaptiveCyclicConnections(BaseFeatureMap):
    """Tree Global Entanglement Feature Map with Refined Adaptive Cyclic Connections.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 sequential blocks (layers) of 10 features each.
    In each layer, uniform R_y rotations are applied to all qubits with an angle computed as π multiplied by the corresponding
    (normalized) feature value. This ensures a linear, non-trainable encoding.

    Following the rotations in each layer, a basic chain entanglement is applied via sequential CNOT gates connecting adjacent
    qubits. Additionally, an adaptive cyclic connection (a CNOT from the last qubit to the first) is selectively inserted in
    layers specified by offline analysis augmented with quantum correlation metrics. 

    After completing all 8 reuploading layers, a final global entanglement is performed using a tree topology. In this tree
    structure, qubits are hierarchically paired via CNOT gates, progressively integrating local encodings into a globally
    correlated state.

    The overall circuit is described by:
      |Φ(x)⟩ = U_tree · ∏_(j=1)^8 [ (∏_(i=1)^9 CNOT(i, i+1) ⋅ δ'_j CNOT(10,1)) ⋅ (∏_(i=1)^10 R_y(π ⋅ x_(10(j-1)+i)) ] |0⟩^(⊗10)

    Parameters:
      - n_qubits: Number of qubits (default: 10).
      - n_layers: Number of layers/blocks (default: 8, corresponding to an 80-dimensional input).
      - scale: Scaling factor for R_y rotations (default: π).
      - adaptive_cyclic_layers: List of 1-indexed layer numbers in which the adaptive cyclic connection is applied.
                                  Default is [3, 6, 8].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scale: float = np.pi, adaptive_cyclic_layers: list = None) -> None:
        """Initialize the Tree Global Entanglement Feature Map with Refined Adaptive Cyclic Connections.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            scale (float): Scaling factor for the R_y rotations. Default is π.
            adaptive_cyclic_layers (list): List of layer indices (1-indexed) where the adaptive cyclic connection is applied.
                                           Default is [3, 6, 8].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.scale = scale
        if adaptive_cyclic_layers is None:
            self.adaptive_cyclic_layers = [3, 6, 8]
        else:
            self.adaptive_cyclic_layers = adaptive_cyclic_layers

    def _apply_tree_entanglement(self, qubits: list) -> None:
        """Recursively apply a tree-topology entanglement using CNOT gates on the given list of qubits.

        This function pairs qubits in the list using CNOT gates and then recursively entangles the representative qubits
        from each pair, forming a hierarchical (tree) entanglement structure.

        Args:
            qubits (list): List of qubit indices to entangle.
        """
        if len(qubits) <= 1:
            return
        reps = []
        for i in range(0, len(qubits) - 1, 2):
            qml.CNOT(wires=[qubits[i], qubits[i + 1]])
            reps.append(qubits[i])
        # If there's an odd qubit out, include it in the next level
        if len(qubits) % 2 == 1:
            reps.append(qubits[-1])
        self._apply_tree_entanglement(reps)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Tree Global Entanglement Feature Map with Refined Adaptive Cyclic Connections.
        
        The 80-dimensional input vector x is divided into n_layers blocks of n_qubits features each. In each layer:
          1. Each qubit is rotated via an R_y gate with angle = scale * x_feature, where scale is typically π.
          2. A chain entanglement is applied using sequential CNOT gates connecting qubit 0 → 1, 1 → 2, ..., (n_qubits-2) → (n_qubits-1).
          3. If the (1-indexed) layer number is in adaptive_cyclic_layers, an additional CNOT from the last qubit to the first is applied.
        After all layers, a final global entanglement is applied using a tree-topology pairing of qubits.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each layer
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Apply uniform R_y rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.scale * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply chain entanglement: sequential CNOTs between adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply adaptive cyclic connection if the (1-indexed) layer is selected
            if (layer + 1) in self.adaptive_cyclic_layers:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Apply the final global entanglement using a tree topology
        all_qubits = list(range(self.n_qubits))
        self._apply_tree_entanglement(all_qubits)
