import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed can be added here.


class LayeredBlockEncodingRing(BaseFeatureMap):
    """
    Layered Block Encoding with Ring Entanglement feature map.

    This feature map encodes an 80-dimensional input into a quantum circuit executed on 10 qubits.
    The input is divided into 8 layers with 10 features per layer. In each layer, the following steps are performed:
      1. Each qubit undergoes a rotation using the RY gate with an angle of 2π times the corresponding normalized feature value.
      2. A ring entanglement layer is applied:
           - For even layers (0-indexed), a standard ring is formed by applying CZ gates between adjacent qubits, i.e. between qubit i and (i+1) mod n_qubits.
           - For odd layers, an offset ring is implemented by applying CZ gates between qubit i and (i+2) mod n_qubits.
      3. Optionally, after odd layers, a fixed multi-qubit interaction layer using Toffoli (CCNOT) gates is added to capture higher-order correlations.

    The resulting circuit implements the transformation:

        Φ(x) = (∏[l=1 to 8] U_ent^(l) ( ⨂[j=1 to 10] RY(2π x_{10(l-1)+j}) )) |0⟩^(⊗10)

    where the kernel is defined as

        K(x, x') = |⟨Φ(x)|Φ(x')⟩|^2.

    Hyperparameters:
      n_qubits   : Number of qubits. Default is 10.
      n_layers   : Number of layers. Default is 8.
      add_toffoli: Boolean flag to include an additional Toffoli multi-qubit interaction layer after odd entanglement layers. Default is False.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, add_toffoli: bool = False) -> None:
        """Initialize the LayeredBlockEncodingRing feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers for encoding. Default is 8.
            add_toffoli (bool): Whether to add a fixed Toffoli gate layer after odd entanglement layers. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        # Each layer is designed to encode 10 features; total features should be n_layers * 10
        self.features_per_layer: int = 10
        self.add_toffoli: bool = add_toffoli

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.

        The input x is an 80-dimensional vector (obtained via PCA) and is divided into 8 layers.
        In each layer, RY rotations encode 10 features followed by an entanglement layer.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Ensure the input has the correct number of features
        expected_features = self.n_layers * self.features_per_layer
        assert x.shape[0] == expected_features, (
            f"Input x must have {expected_features} features, got {x.shape[0]} instead."
        )

        # Iterate over each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            # Rotation layer: apply RY rotations to each qubit
            for qubit in range(self.n_qubits):
                angle: float = 2 * np.pi * x[start_idx + qubit]
                qml.RY(phi=angle, wires=[qubit])

            # Entanglement layer: apply a ring connectivity pattern
            if layer % 2 == 0:
                # Even layer: standard ring entanglement using CZ gates between adjacent qubits
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
            else:
                # Odd layer: offset ring entanglement using CZ gates between qubit i and (i+2) mod n_qubits
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 2) % self.n_qubits])
                
                # Optionally add a multi-qubit interaction layer using fixed Toffoli (CCNOT) gates
                if self.add_toffoli:
                    # Apply Toffoli gate on groups of three consecutive qubits in a cyclic manner
                    for i in range(0, self.n_qubits, 3):
                        qml.Toffoli(wires=[i, (i + 1) % self.n_qubits, (i + 2) % self.n_qubits])
