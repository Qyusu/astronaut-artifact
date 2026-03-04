import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveBlockScaledChainFeatureMapWithPeriodicCyclicConnections(BaseFeatureMap):
    """Adaptive Block-Scaled Chain Feature Map with Periodic Cyclic Connections.

    This feature map segments an 80-dimensional PCA-reduced input into 8 blocks (layers) of 10 features each.
    For each block j (j = 1,...,8), every qubit is encoded using an R_y rotation with an angle computed as:

        angle = α_j * π * x

    where α_j is the block-specific scaling factor (determined offline via robust statistical methods).
    Immediately following the local encoding, a chain entanglement layer is applied using sequential CNOT gates
    connecting adjacent qubits (from qubit 0 to qubit 9). In selected blocks (by default, in the 3rd and 6th layers),
    a cyclic entanglement is introduced via a CNOT from the last qubit (qubit 9) to the first qubit (qubit 0).
    Finally, a global chain entanglement layer is applied to fuse the encoded blocks into a coherent quantum state.

    The overall circuit is given by:

        |Φ(x)⟩ = U_chain^(global) · ∏_(j=1)^8 [ (∏_(i=0)^8 CNOT(i, i+1) × { if j ∈ {3,6} then CNOT(9, 0) else I } )
                   · (∏_(i=0)^9 R_y(α_j π · x_[10*(j-1)+i])) ] |0⟩^(⊗10)

    where U_chain^(global) = ∏_(i=0)^8 CNOT(i, i+1).

    Parameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
      - alpha_list (list of float): List of block-specific scaling factors [α_1, α_2, ..., α_8].
                                    Default is [1.0, 1.0, ..., 1.0].
      - cyclic_blocks (list of int): List of 1-indexed layer numbers where a cyclic connection is applied.
                                     Default is [3, 6].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha_list: list = None, cyclic_blocks: list = None) -> None:
        """Initialize the Adaptive Block-Scaled Chain Feature Map with Periodic Cyclic Connections.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            alpha_list (list of float): Block-specific scaling factors. If None, all factors are set to 1.0.
            cyclic_blocks (list of int): 1-indexed layer numbers in which to apply the cyclic connection. Default is [3, 6].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        if alpha_list is None:
            self.alpha_list = [1.0 for _ in range(n_layers)]
        else:
            if len(alpha_list) != n_layers:
                raise ValueError(f"alpha_list must have {n_layers} elements, but got {len(alpha_list)}")
            self.alpha_list = alpha_list

        if cyclic_blocks is None:
            self.cyclic_blocks = [3, 6]  # Layers where cyclic connection is applied (1-indexed)
        else:
            self.cyclic_blocks = cyclic_blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Adaptive Block-Scaled Chain Feature Map with Periodic Cyclic Connections.
        
        The input x must be an 80-dimensional vector (n_layers * n_qubits features).
        For each layer, the circuit performs the following operations:
          1. Local encoding: Each qubit is rotated via an R_y gate with angle = α_j * π * x_feature,
             where the feature is taken from the corresponding block and α_j is the block-specific scaling factor.
          2. Chain entanglement: Sequential CNOT gates connect adjacent qubits (from qubit 0 to qubit 9).
          3. Periodic cyclic connection: If the current layer (1-indexed) is in cyclic_blocks, apply a CNOT from qubit 9 to qubit 0.
        After processing all layers, a final global chain entanglement is applied across all qubits.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each layer (block)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Apply local R_y rotations with block-specific scaling
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.alpha_list[layer] * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Chain entanglement: sequential CNOT gates connecting adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply periodic cyclic connection in selected layers (using 1-indexing for layers)
            if (layer + 1) in self.cyclic_blocks:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Final global chain entanglement layer
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
