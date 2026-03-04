import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class LayeredRotationalZZFeatureMap(BaseFeatureMap):
    """Layered Rotational ZZ Feature Map.

    This feature map encodes an 80-dimensional feature vector (obtained via PCA) into a 10-qubit quantum circuit
    through 8 layers. In each layer, 10 features are encoded using single-qubit RY rotations with angles given by
    f(x) = αₗ * x, where αₗ is a layer-specific scaling constant (default is 2π). After the rotations, CZ gates
    are applied in a ring topology to entangle neighboring qubits, thus capturing intra-layer feature correlations.

    The final circuit prepares the quantum state |Φ(x)⟩ whose inner product with that of another sample yields the
    kernel K(x, x') = |⟨Φ(x)|Φ(x')⟩|² used in QSVM classification.
    
    Args:
        n_qubits (int): Number of qubits. Although the design is independent of the number of qubits,
                        it is executed on a 10-qubit simulator by default.
        n_layers (int): Number of layers to apply. Each layer encodes n_qubits features. Default is 8.
        alpha_list (Optional[List[float]]): List of scaling coefficients for each layer. If not provided, each is set to 2π.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha_list: Optional[List[float]] = None) -> None:
        """Initialize the Layered Rotational ZZ Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            n_layers (int): Number of layers in the feature map circuit.
            alpha_list (Optional[List[float]]): Optional list of rotation scaling factors per layer. 
                                                  If None, each layer uses 2π as the scaling factor.
        """
        # Initialize the base feature map with the given platform and number of qubits.
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Set layer-specific rotation scaling factors
        if alpha_list is None:
            # Default: use 2π for each layer
            self.alpha_list: List[float] = [2 * np.pi for _ in range(n_layers)]
        else:
            if len(alpha_list) != n_layers:
                raise ValueError(f"alpha_list must have length equal to n_layers ({n_layers}).")
            self.alpha_list = alpha_list

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit representing the layered rotational ZZ feature map.

        The circuit is composed of n_layers layers. In each layer:
          1. Apply an RY rotation on each qubit with gate angle = αₗ * x, where x are consecutive features.
          2. Apply controlled-Z (CZ) gates in a ring topology to entangle neighbouring qubits.

        Args:
            x (np.ndarray): Input data sample of shape (n_layers * n_qubits,), i.e. (80,) by default.
        """
        # Ensure that the input data has the expected dimension
        expected_length = self.n_layers * self.n_qubits
        if x.size != expected_length:
            raise ValueError(f"Input data must have {expected_length} features, but got {x.size}.")

        # Loop over each layer
        for layer in range(self.n_layers):
            # Apply RY rotations on each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Determine the index for the feature associated with this qubit in the layer
                feature_index = layer * self.n_qubits + qubit
                angle = self.alpha_list[layer] * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Apply entangling CZ gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
