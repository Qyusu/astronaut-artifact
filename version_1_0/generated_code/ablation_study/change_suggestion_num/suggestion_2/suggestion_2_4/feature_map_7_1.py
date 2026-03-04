import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Differentiated Scaling with Star Global Entanglement Feature Map.
    
    In this feature map, the 80-dimensional input vector is divided into eight blocks of 10 features each.
    Each block (layer) is sequentially reuploaded into a 10-qubit system. For each layer:
      - Each qubit is rotated using an RY gate with an angle determined by the associated input value.
        For odd-numbered layers (1, 3, 5, 7) the angle is π*x, while for even-numbered layers (2, 4, 6, 8)
        the angle is 1.1π*x.
      - A chain entanglement is applied using CNOT gates between neighboring qubits. In even-numbered
        layers an extra cyclic connection (from the last qubit back to the first) is also applied.
    
    After all eight layers, a final global entanglement stage is performed in a star configuration.
    In this stage, a chosen hub qubit (here, qubit 0 corresponding to the paper's qubit 1) is
    entangled via CZ gates with all the other qubits, enhancing long-range correlations.
    
    The overall circuit is given by:
      |Φ(x)⟩ = U_star [∏(j=1 to 8) ( U_ent^(j) [∏(k=1 to 10) RY(s_j * x[10*(j-1)+k]) ] )] |0⟩^(⊗10)
    where s_j = π for odd layers and 1.1π for even layers, U_ent^(j) is the chain entanglement
    (with an extra cyclic CNOT in even layers), and U_star is the star global entanglement
    implemented with CZ gates from the hub qubit to all others.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale_odd: float = np.pi, scale_even: float = 1.1 * np.pi) -> None:
        """Initialize the Differentiated Scaling with Star Global Entanglement Feature Map.
        
        Args:
            n_qubits (int): The number of qubits used in the circuit (typically 10).
            n_layers (int, optional): Number of layers (blocks) to reupload the features. Default is 8.
            scale_odd (float, optional): Scaling factor for odd-numbered layers. Default is π.
            scale_even (float, optional): Scaling factor for even-numbered layers. Default is 1.1π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale_odd: float = scale_odd
        self.scale_even: float = scale_even

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Differentiated Scaling with Star Global Entanglement Feature Map.
        
        The input feature vector 'x' should have a length equal to n_qubits * n_layers (typically 80).
        For each of the 8 layers:
          1. Each qubit is rotated using an RY gate with an angle equal to the layer-specific scaling factor
             multiplied by the corresponding feature value (π for odd layers, 1.1π for even layers).
          2. A chain entanglement is applied using sequential CNOT gates between adjacent qubits. For even layers,
             an extra cyclic CNOT connection from the last qubit back to the first is added.
        After all layers, a final star global entanglement stage is applied, where a hub qubit (qubit 0) is
        entangled via CZ gates with all other qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_features}.")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            offset: int = layer * self.n_qubits
            # Select scaling factor: odd layers (j odd, i.e., layer index 0,2,4,6) use scale_odd,
            # even layers (j even, i.e., layer index 1,3,5,7) use scale_even
            if layer % 2 == 0:
                scaling: float = self.scale_odd
            else:
                scaling: float = self.scale_even
            
            # Apply RY rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = offset + qubit
                angle: float = scaling * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply chain entanglement for the current layer
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # For even-numbered layers (layer index odd), add a cyclic connection from last qubit to the first
            if layer % 2 == 1:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Apply final global entanglement in a star configuration using CZ gates
        # Choose hub qubit as qubit 0 (corresponding to qubit 1 in 1-indexed notation)
        hub: int = 0
        for target in range(1, self.n_qubits):
            qml.CZ(wires=[hub, target])
