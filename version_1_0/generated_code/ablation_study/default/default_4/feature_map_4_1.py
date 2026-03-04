import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GlobalTerminalChainEntanglementFeatureMap(BaseFeatureMap):
    """Global Terminal Chain Entanglement Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 blocks of 10 features each. In each of the 8 layers,
    non-trainable R_y rotations are applied to each qubit, where the rotation angles are set by multiplying the corresponding
    feature value by a scaling factor α (default π). Immediately after the rotations, a chain entanglement is effected
    by applying CNOT gates sequentially from qubit 0 to 1, 1 to 2, ..., 8 to 9, with an additional adaptive cyclic connection
    from qubit 9 back to qubit 0 (activated based on an offline-computed separability index and local robustness measures).
    After processing all layers, a final global entanglement layer (implemented as a chain entanglement) aggregates the
    information from the blocks, enhancing inter-block interactions and robustness to adversarial perturbations.

    The overall quantum state is prepared as:
      |Φ(x)⟩ = U_global · [∏_(j=1)^8 ( U_chain^(j) · ∏_(i=1)^10 R_y(α · x_(10*(j-1)+i)) )] |0⟩^(⊗10)

    Default parameters:
      - n_qubits: 10
      - n_layers: 8
      - scale (α): π
      - adaptive_cycle: Boolean flag to enable the cyclic connection from the last qubit back to the first (default True).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, scale: float = np.pi, adaptive_cycle: bool = True) -> None:
        """Initialize the Global Terminal Chain Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers. For an 80-dimensional input divided into blocks of 10 features, default is 8.
            scale (float): Scaling factor α for the R_y rotations. Default is π.
            adaptive_cycle (bool): If True, apply an adaptive cyclic connection (CNOT from last to first qubit) in each entanglement layer.
                                   Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.scale = scale
        self.adaptive_cycle = adaptive_cycle

    def _apply_chain_entanglement(self) -> None:
        """Apply a chain entanglement using CNOT gates sequentially across adjacent qubits.

        This function applies CNOT gates from qubit 0 to qubit 1, 1 to 2, ..., up to qubit (n_qubits - 2) to (n_qubits - 1).
        If adaptive_cycle is enabled, an additional CNOT gate is applied from the last qubit back to the first.
        """
        # Apply sequential CNOT gates
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        
        # Apply adaptive cyclic connection if enabled
        if self.adaptive_cycle:
            qml.CNOT(wires=[self.n_qubits - 1, 0])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Global Terminal Chain Entanglement Feature Map.
        
        The 80-dimensional input vector x is divided into n_layers (default 8) blocks of n_qubits (10) features each.
        In each layer, the circuit performs the following steps:
          1. For each qubit, apply an R_y rotation with an angle computed as scale * x_feature, where x_feature is the corresponding
             element from the input block.
          2. Apply a chain entanglement layer using CNOT gates and an adaptive cyclic connection (if enabled).
        After processing all layers, a final global chain entanglement is applied to aggregate the block-wise encodings.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each layer
        for layer in range(self.n_layers):
            # Apply R_y rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = self.scale * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply chain entanglement for the current layer
            self._apply_chain_entanglement()
        
        # Apply the final global chain entanglement layer
        self._apply_chain_entanglement()
