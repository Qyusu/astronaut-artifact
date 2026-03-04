import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CascadedHybridEntanglementFeatureMap(BaseFeatureMap):
    """Cascaded Hybrid Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into 8 blocks (layers) of 10 features each.
    An offline analysis can guide the grouping of highly correlated features, but here we assume a sequential
    ordering, i.e. the mapping P(b, j) = b * n_qubits + j, with n_qubits=10 and n_layers=8 by default.

    For each block:
      - The 10 features are encoded into the 10 qubits via R_y rotations with angles 2π*x, ensuring a non-compressed, linear mapping.
      - A local ring entanglement is applied using nearest-neighbor controlled-Z (CZ) gates arranged in a cyclic manner,
        which mixes the feature information locally.

    After processing all blocks, a global star entanglement operation is performed. In this global entanglement,
    one qubit from each block is selected in a round-robin fashion (i.e. hub = block index modulo n_qubits).
    A central hub (taken as the hub of the first block) is then entangled with all other block hubs using CZ gates,
    thereby interconnecting information from all blocks and capturing both localized and holistic data correlations.

    Overall, the circuit is described by the formula:
      |Φ(x)⟩ = U_star [ ⨂_{b=0}^{7} ( U_ring^(b) ( ⨂_{j=1}^{10} R_y(2π * x_{P(b,j)}) ) ) ] |0⟩

    Note: This implementation is designed to run on a 10-qubit simulator.
    """
    
    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Cascaded Hybrid Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_layers (int, optional): Number of blocks (layers) to partition the input features. Default is 8.
                                      It is expected that n_qubits * n_layers equals the total number of features (e.g. 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = self.n_qubits * self.n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cascaded Hybrid Entanglement Feature Map.
        
        The input vector x is expected to have a shape (total_features,), where total_features = n_qubits * n_layers.
        For each block (b from 0 to n_layers-1):
          1. Linearly embed the block's features onto the qubits using R_y rotations with angles 2π*x.
          2. Apply a local ring entanglement by connecting neighboring qubits with CZ gates in a cyclic manner.
        After processing all blocks, a global star entanglement is applied:
          - For each block, a hub qubit is selected in a round-robin fashion (hub = b mod n_qubits).
          - A central hub (from the first block) is chosen, which is then entangled via CZ gates with the hubs from the other blocks.
        
        Args:
            x (np.ndarray): Input feature vector of shape (total_features,). For default settings, this is (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store the hub qubit for each block
        block_hubs = []
        
        # Process each block sequentially
        for block in range(self.n_layers):
            # For the current block, apply R_y rotations to each qubit
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit  # Mapping: P(b, j) = b * n_qubits + j
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)

            # Apply local ring entanglement within the block using CZ gates
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            # Complete the ring: entangle the last qubit with the first
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Select the hub qubit for this block in a round-robin manner
            hub = block % self.n_qubits
            block_hubs.append(hub)

        # Global star entanglement across blocks
        # Choose the hub from the first block as the central hub
        central_hub = block_hubs[0]
        for hub in block_hubs[1:]:
            qml.CZ(wires=[central_hub, hub])
