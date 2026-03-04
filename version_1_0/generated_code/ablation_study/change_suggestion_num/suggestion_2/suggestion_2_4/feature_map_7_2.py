import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Chain Reuploading with Final All-to-All Global Entanglement Feature Map.

    In this feature map, the 80 PCA-reduced features are partitioned into eight blocks that are reuploaded sequentially
    into a quantum 10-qubit state. For each layer:
      - A block of 10 features is encoded using RY rotations with a fixed scaling factor (π),
        thereby ensuring phase coherence across layers.
      - A chain entanglement is implemented using a series of forward-direction CNOT gates connecting consecutive qubits.
    After all eight layers, a final global entanglement is applied via CZ gates in an all-to-all configuration, where
    every pair of qubits (i, j) with i < j is entangled. This final entanglement stage enhances long-range correlations
    while enabling parallel gate scheduling to reduce circuit depth.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi) -> None:
        """Initialize the Uniform Chain Reuploading with Final All-to-All Global Entanglement Feature Map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit (typically 10).
            n_layers (int, optional): Number of layers (blocks) to sequentially encode the features. Default is 8.
            scale (float, optional): Fixed scaling factor for the RY rotations (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale  # fixed scaling for all RY rotations

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Chain Reuploading with Final All-to-All Global Entanglement Feature Map.
        
        The 80-dimensional input is divided into eight blocks of 10 features. Each block is encoded by applying:
          - RY rotations on each qubit with an angle equal to π multiplied by the corresponding feature value.
          - A chain entanglement using forward-direction CNOT gates between adjacent qubits.
        After processing all layers, a final stage of global entanglement is performed by applying CZ gates between
        every distinct pair of qubits (all-to-all entanglement).
        
        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match the expected {expected_features}.")

        # Sequentially reupload each block of features
        for layer in range(self.n_layers):
            offset: int = layer * self.n_qubits
            # Apply RY rotations to encode the features for the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = offset + qubit
                angle: float = self.scale * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement with forward CNOTs connecting adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Apply final global all-to-all entanglement using CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
