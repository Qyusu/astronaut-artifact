import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StarGlobalEntanglementFeatureMapWithBlockSpecificScaling(BaseFeatureMap):
    """Star Global Entanglement Feature Map with Block-Specific Scaling.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 sequential blocks (layers) of 10 features each.
    Prior to encoding, the input features are assumed to be normalized. In each block j, every qubit is rotated via an
    R_y gate with an angle computed as (α_j * π * x), where α_j is a fixed scaling constant determined offline.
    After the rotations, a chain entanglement is applied using sequential CNOT gates connecting adjacent qubits.
    Additionally, an adaptive cyclic connection (CNOT from the last qubit to the first) is inserted in selected layers
    (e.g., layers 3, 6, and 8). Finally, a global star entanglement layer is applied where the hub qubit (qubit 0) is
    entangled with every other qubit via fixed CNOT operations.

    The overall operation is given by:
      |Φ(x)⟩ = U_star · ∏_(j=1)^8 [ U_chain^(j) · ∏_(i=1)^10 R_y(α_j π x_{10(j-1)+i}) ] |0⟩^(⊗10)

    Parameters:
      - n_qubits: number of qubits (default: 10).
      - n_layers: number of layers/blocks (default: 8, corresponding to an 80-dimensional input).
      - scaling_factors: list of block-specific scaling constants α_j (default: [1, 1, ..., 1]).
      - cyclic_layers: list of layer indices (1-indexed) in which the cyclic connection is applied (default: [3, 6, 8]).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scaling_factors: list = None, cyclic_layers: list = None) -> None:
        """Initialize the Star Global Entanglement Feature Map with Block-Specific Scaling.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            scaling_factors (list): List of scaling constants α_j for each layer. Default is None, which sets all to 1.
            cyclic_layers (list): List of layer indices (1-indexed) where the adaptive cyclic connection is applied.
                                  Default is [3, 6, 8].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        if scaling_factors is None:
            self.scaling_factors = [1.0] * n_layers
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"scaling_factors must have {n_layers} elements, but got {len(scaling_factors)}")
            self.scaling_factors = scaling_factors

        if cyclic_layers is None:
            self.cyclic_layers = [3, 6, 8]
        else:
            self.cyclic_layers = cyclic_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Star Global Entanglement Feature Map with Block-Specific Scaling.

        The 80-dimensional input vector x is divided into n_layers blocks of n_qubits features each.
        For each layer j:
          1. Each qubit i is rotated via an R_y gate with angle = scaling_factors[j] * π * x_feature,
             where x_feature is x[10*(j) + i].
          2. A chain entanglement is applied via CNOT gates connecting adjacent qubits (from qubit 0 to qubit n_qubits-1).
          3. If the (1-indexed) layer number is in cyclic_layers, an additional CNOT from the last qubit to the first is
             applied.
        Finally, a global star entanglement layer is applied where qubit 0 acts as the hub and is entangled with all
        other qubits.

        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")

        # Process each layer (block)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            alpha = self.scaling_factors[layer]
            # Apply R_y rotations for each qubit using the block-specific scaling factor
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = alpha * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Chain entanglement: apply CNOT gates sequentially along the chain
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply adaptive cyclic connection if the current layer (1-indexed) is in cyclic_layers
            if (layer + 1) in self.cyclic_layers:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Final global star entanglement layer: use qubit 0 as the hub and entangle with all other qubits
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
