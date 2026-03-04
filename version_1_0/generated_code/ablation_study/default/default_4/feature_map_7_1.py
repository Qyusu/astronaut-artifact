import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridAdaptiveStarChainFeatureMap(BaseFeatureMap):
    """Hybrid Adaptive Star-Chain Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 sequential blocks (layers), each containing 10 features.
    In each block j (j = 1,...,8), every qubit is rotated via an R_y gate with an angle computed as

        angle = α_j * π * x

    where α_j is a block-specific scaling factor (determined offline, e.g., via robust statistical analysis).
    Following the local encoding, chain entanglement is established using sequential CNOT gates connecting adjacent
    qubits (i.e., qubit 0 → 1, 1 → 2, …, 8 → 9). Additionally, a cyclic connection (CNOT from qubit 9 to qubit 0) is
    applied in selected blocks (by default, in the 3rd and 6th blocks) to enhance global information propagation.

    After processing all blocks, a hybrid global entanglement layer fuses the encoded data by first applying chain
    connectivity and then a star topology where a designated hub qubit (qubit 0) is connected via CNOT gates to all
    other qubits.

    The overall circuit is given by:

      |Φ(x)⟩ = U_global^(hybrid) · ∏_(j=1)^8 [ ( ∏_(i=1)^9 CNOT(i, i+1) × { if j ∈ {3,6} then CNOT(10,1) else I } ) · (∏_(i=1)^10 R_y(α_j π · x_(10(j-1)+i)) ) ] |0⟩^(⊗10)

    with

      U_global^(hybrid) = (∏_(i=1)^9 CNOT(i, i+1)) · (∏_(i=2)^10 CNOT(1, i))

    Note: Qubit indices are 0-indexed in the implementation, so:
      - The 10 qubits are labeled 0,...,9.
      - The chain entanglement connects qubits 0→1, 1→2, …, 8→9, and the cyclic connection (when applied) is from qubit 9 to 0.
      - The global star entanglement uses qubit 0 as the hub, connecting it to qubits 1 through 9.

    Parameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - n_layers (int): Number of layers (blocks). Default is 8 (corresponding to an 80-dimensional input).
      - alpha_list (list of float): Block-specific scaling factors [α_1, α_2, ..., α_8]. Default is [1.0]*8.
      - cyclic_blocks (list of int): 1-indexed layers in which to apply the cyclic connection (CNOT from qubit 9 to 0).
                                     Default is [3, 6].
    """
    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha_list: list = None, cyclic_blocks: list = None) -> None:
        """Initialize the Hybrid Adaptive Star-Chain Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            alpha_list (list of float): List of block-specific scaling factors. Default is None, which sets all to 1.0.
            cyclic_blocks (list of int): List of 1-indexed layer numbers where a cyclic connection is applied.
                                         Default is None, which sets it to [3, 6].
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
            self.cyclic_blocks = [3, 6]  # 1-indexed layers
        else:
            self.cyclic_blocks = cyclic_blocks
            
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hybrid Adaptive Star-Chain Feature Map.
        
        The input x is expected to be an 80-dimensional vector (n_layers * n_qubits).
        For each layer (block):
          1. Apply local R_y rotations on each qubit with an angle = α_j * π * x_feature.
          2. Establish chain entanglement with sequential CNOT gates connecting adjacent qubits.
          3. For layers specified in cyclic_blocks, apply an additional cyclic connection (CNOT from qubit 9 to qubit 0).
        After all layers, apply a hybrid global entanglement layer that first applies chain connectivity and then a star
        topology (with qubit 0 as the hub).
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each layer (block)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Local encoding: Apply R_y rotations for each qubit in the current block
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.alpha_list[layer] * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Chain entanglement: sequential CNOT gates connecting qubits 0->1, 1->2, ..., 8->9
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i+1])
            
            # Apply additional cyclic connection in selected layers (cyclic_blocks are 1-indexed)
            if (layer + 1) in self.cyclic_blocks:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Final Hybrid Global Entanglement Layer
        # First, apply chain connectivity over all qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i+1])
        # Then, apply star connectivity with qubit 0 as the hub connected to all other qubits
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
