import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveBlockScaledStarFeatureMapWithMultipleCyclicConnections(BaseFeatureMap):
    """Adaptive Block-Scaled Star Feature Map with Multiple Cyclic Connections.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 sequential blocks (layers) of 10 features each.
    For each block j (j = 1,...,8), every qubit is encoded using an R_y rotation with an angle computed as:

        angle = α_j * π * x

    where α_j is a block-specific scaling factor determined offline via higher-order statistical measures
    (e.g., mean, variance, skewness, kurtosis). After the local encoding of each block, a chain entanglement is
    established using sequential CNOT gates connecting adjacent qubits. In addition, a fixed cyclic connection
    (a CNOT from the last qubit to the first qubit) is applied in the 3rd and 6th blocks to promote robust
    global correlations. Finally, a global star entanglement layer is applied, in which the hub qubit (qubit 0)
    is connected to all other qubits via CNOT gates, thereby unifying the local encodings into a coherent global state.

    The overall quantum state is prepared as:

        |Φ(x)⟩ = U_star × ∏(j=1 to 8)[ ( ∏(i=0 to 8) CNOT(wires=[i, i+1]) × { CNOT(wires=[9, 0]) if j ∈ {3,6} else I } )
                   × ( ∏(i=0 to 9) R_y(phi = α_j * π * x_[10*j + i - 10]) ) ] |0⟩^(⊗10)

    where U_star = ∏(i=1 to 9) CNOT(wires=[0, i]).

    Parameters:
      - n_qubits (int): Number of qubits (default: 10).
      - n_layers (int): Number of layers (blocks); for an 80-dimensional input, default is 8.
      - alpha_list (list of float): A list of block-specific scaling factors [α₁, α₂, ..., α₈].
                                    Default is [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha_list: list = None) -> None:
        """Initialize the Adaptive Block-Scaled Star Feature Map with Multiple Cyclic Connections.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks); for an 80-dimensional input, default is 8.
            alpha_list (list of float): Block-specific scaling factors. If None, they are all set to 1.0.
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

        # Optional: Perform an initial calibration phase via quantum process tomography and set up error mitigation strategies
        self._calibrate()

    def _calibrate(self) -> None:
        """Placeholder for calibration routines (e.g., quantum process tomography, Bit Flip Tolerance).
        In practice, this method would adjust parameters to mitigate hardware drift and noise.
        """
        # Calibration routines would be implemented here. For now, simply mark as calibrated.
        self.calibrated = True

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Adaptive Block-Scaled Star Feature Map with Multiple Cyclic Connections.
        
        The input x is expected to be an 80-dimensional vector (n_layers * n_qubits features).
        For each block (layer):
          1. Apply R_y rotations on each qubit with an angle = α_j * π * x_feature (local encoding).
          2. Apply chain entanglement using sequential CNOT gates connecting adjacent qubits (from qubit 0 to qubit 9).
          3. In the 3rd and 6th blocks (1-indexed), additionally apply a cyclic connection (CNOT from qubit 9 to qubit 0).
        After processing all blocks, apply a final global star entanglement layer by connecting the hub qubit (qubit 0)
        to all other qubits via CNOT gates.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each block (layer)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Local encoding: Apply R_y rotations with block-specific scaling
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.alpha_list[layer] * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Chain entanglement: Sequential CNOT gates connecting adjacent qubits (0 to 1, 1 to 2, ..., 8 to 9)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Minimal cyclic enhancement: Apply extra cyclic connection only in the 3rd and 6th blocks (1-indexed)
            if (layer + 1) in {3, 6}:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Final global star entanglement: Connect hub qubit (qubit 0) to every other qubit
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
