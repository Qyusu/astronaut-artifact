import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Calibrated Progressive Scaling with Final Global All-to-All Entanglement Feature Map.

    In this design, the full 80-dimensional PCA-reduced input is sequentially injected into the quantum circuit over eight layers.
    In the j-th layer (j = 1,...,8), each of the qubits undergoes an RY rotation with an angle computed as:
        angle = π * (1 + δ * (j - 1)) * input_feature
    where δ is set to 0.03 for a gentle incremental increase in the rotation angle.

    After each rotation layer, a chain entanglement is applied using CNOT gates. To mitigate systematic gate errors on NISQ devices,
    the ordering of the CNOT chain alternates between layers. For odd-numbered layers, the chain is applied in a forward direction
    (from qubit 0 to qubit n-1), while for even-numbered layers the chain is applied in the reverse direction (from qubit n-1 to qubit 0).

    After processing all eight layers, a final global all-to-all entanglement stage is applied using CZ gates between every 
    distinct pair of qubits, thereby integrating local correlations into a cohesive global quantum state.

    The expected input is an 80-dimensional vector (with values normalized to [0, 1]), which is partitioned into eight blocks
    corresponding to the reuploading layers on a circuit of n_qubits (expected to be 10 for this implementation).
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, delta: float = 0.03, scale: float = np.pi) -> None:
        """
        Initialize the Calibrated Progressive Scaling with Final Global All-to-All Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (typically 10 for this implementation).
            n_layers (int, optional): Number of reuploading layers. Default is 8.
            delta (float, optional): Scaling factor for the progressive rotation angles. Default is 0.03.
            scale (float, optional): Base scaling factor (multiplied by π) for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.delta: float = delta
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map.

        The 80-dimensional input x is split into eight blocks (each containing n_qubits features).
        For each layer j (1-indexed):
          1. Each qubit k receives an RY rotation with angle:
                 angle = scale * (1 + delta * (j - 1)) * x[(j-1)*n_qubits + k]
          2. An alternating CNOT chain is applied for local entanglement:
             - For odd layers, CNOT gates are applied from qubit i to i+1 in forward order.
             - For even layers, CNOT gates are applied in reverse order from qubit i to i-1.

        After all layers are processed, a final global all-to-all entanglement stage is applied using CZ gates
        between every pair of distinct qubits.

        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * n_layers,).
        """
        expected_features = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_features}.")

        # Process each reuploading layer
        for j in range(1, self.n_layers + 1):
            offset = (j - 1) * self.n_qubits
            # Apply RY rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index = offset + qubit
                angle = self.scale * (1 + self.delta * (j - 1)) * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply alternating CNOT chain for local entanglement
            if j % 2 == 1:
                # Odd layer: forward ordering of CNOT chain
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            else:
                # Even layer: reverse ordering of CNOT chain
                for i in range(self.n_qubits - 1, 0, -1):
                    qml.CNOT(wires=[i, i - 1])

        # Final global all-to-all entanglement: apply CZ gates between every pair of distinct qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
