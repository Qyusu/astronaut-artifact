import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayeredPauliRotationGlobalEntangler(BaseFeatureMap):
    """Layered Pauli-Rotation Global Entangler feature map.

    This quantum feature map applies a dual-axis rotational encoding that sequentially applies
    R_z and R_x gates to each qubit with angles set as 2π times the corresponding normalized feature value.
    The 80-dimensional PCA-reduced input is partitioned into 8 layers, each handling 10 features (one per qubit).
    After the rotations in each layer, a ring of controlled-Z (CZ) gates is applied to globally entangle
    the qubits, ensuring that local feature information is effectively distributed across the quantum state.
    
    The structure is defined as:
      |Φ(x)⟩ = ∏_{l=0}^{7} ( U_CZ ⨂_{j=1}^{10} R_z(2π x_{10l+j}) R_x(2π x_{10l+j}) ) |0⟩
    
    Note: Although the design is conceptually independent of the number of qubits, it is configured
    for a 10-qubit simulator by default.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Layered Pauli-Rotation Global Entangler feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_layers (int, optional): Number of layers to partition the input features. Default is 8.
                                       (n_qubits * n_layers must equal the total number of features, e.g., 80.)
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = self.n_qubits * self.n_layers  # Expecting 80 features for default settings

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Layered Pauli-Rotation Global Entangler feature map.

        The circuit is composed of n_layers layers. In each layer:
          - For each qubit, an R_z and an R_x rotation are applied sequentially with an angle of 2π multiplied by
            the corresponding normalized feature value.
          - A global entanglement step is performed by applying a ring of controlled-Z (CZ) gates that connect
            each qubit to its nearest neighbor, with the last qubit connected back to the first.

        Args:
            x (np.ndarray): Input data vector of shape (total_features,),
                            where total_features = n_qubits * n_layers (default: 80).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        # Iterate through each layer
        for layer in range(self.n_layers):
            # Apply dual-axis rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = 2.0 * np.pi * x[feature_index]
                # Apply R_z rotation followed by R_x rotation
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)

            # Apply a ring of controlled-Z (CZ) gates to globally entangle the qubits
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            # Complete the ring by entangling the last qubit with the first
            qml.CZ(wires=[self.n_qubits - 1, 0])
