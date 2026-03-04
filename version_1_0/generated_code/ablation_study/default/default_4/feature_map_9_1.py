import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformScalingHybridCyclicStarFeatureMap(BaseFeatureMap):
    """Uniform Scaling Hybrid Cyclic Star Feature Map.

    This feature map segments an 80-dimensional input (PCA-reduced) into 8 sequential blocks of 10 features each.
    In each block, every qubit is encoded using an R_y rotation with an angle computed as:

        angle = alpha * π * x

    where alpha is a uniform scaling factor (default is 1.0) ensuring a strictly linear, non-trainable encoding.
    Following each encoding layer, a chain entanglement is implemented via sequential CNOT gates connecting adjacent qubits.
    To further enhance global correlations, fixed cyclic connections are introduced in the 3rd and 6th blocks
    (i.e., a CNOT from the last qubit to the first qubit is applied in these blocks).
    Finally, a global entanglement stage is executed using a star topology, where the hub qubit (qubit 0) is
    connected via CNOT gates to all other qubits.

    The overall circuit is given by:

      |Φ(x)⟩ = U_star · ∏(j=1 to 8) [ ( ∏(i=1 to 9) CNOT(i,i+1) × { CNOT(10,1) if j ∈ {3,6} else I } ) · ( ∏(i=1 to 10) R_y(α π · x_(10(j-1)+i)) ) ] |0⟩^(⊗10)

    with U_star = ∏(i=2 to 10) CNOT(1,i) (using 1-indexed notation), which translates to connecting qubit 0 (hub) to all
    other qubits in 0-indexed notation.

    Parameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - n_layers (int): Number of layers (blocks). Default is 8.
      - alpha (float): Uniform scaling factor for the R_y rotations. Default is 1.0.
    """
    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha: float = 1.0) -> None:
        """Initialize the Uniform Scaling Hybrid Cyclic Star Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            alpha (float): Uniform scaling factor to compute rotation angles as alpha * π * x. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Scaling Hybrid Cyclic Star Feature Map.
        
        The input x must be an 80-dimensional vector, segmented into n_layers blocks of n_qubits features each.
        For each block (layer):
          1. Apply R_y rotations on each qubit with angle = alpha * π * x_feature.
          2. Apply a chain entanglement via sequential CNOT gates connecting qubits 0 → 1, 1 → 2, ..., 8 → 9.
          3. In the 3rd and 6th blocks (1-indexed), add an extra cyclic connection by applying a CNOT from qubit 9 to qubit 0.
        After all blocks are processed, a final global star entanglement is applied by connecting the hub qubit (qubit 0)
        to all other qubits.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each block (layer)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Apply R_y rotations for the current block
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.alpha * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Chain entanglement: Sequential CNOT gates connecting adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Add cyclic connection in the 3rd and 6th blocks (1-indexed)
            if (layer + 1) in {3, 6}:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Final global entanglement using a star topology: Hub at qubit 0 connected to all others
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
