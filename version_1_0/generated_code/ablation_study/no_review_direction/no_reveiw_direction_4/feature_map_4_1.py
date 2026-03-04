import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class VariableOverlapHybridEntanglementFeatureMap(BaseFeatureMap):
    """
    Variable Overlap Hybrid Entanglement Feature Map.

    This feature map reuploads an 80-dimensional input vector across 8 layers, with each layer embedding 10 features
    selected cyclically using a stride of 5. For each layer l (1 ≤ l ≤ 8) and qubit i (1 ≤ i ≤ n_qubits), the feature index
    is computed as:
        k(l,i) = (((l-1)*5 + (i-1)) mod 80) + 1
    (adapted to 0-indexing as: ((layer * stride) + qubit) mod 80), ensuring that consecutive layers share overlapping features.

    For odd-numbered layers (in one-indexing, corresponding to layer indices 0, 2, 4, ... in Python),
      the rotations are applied as:
          R_y(π * x_k) followed by R_z((π/2) * x_k).
    For even-numbered layers (in one-indexing, corresponding to layer indices 1, 3, 5, ... in Python),
      the rotation order is reversed: R_z((π/2) * x_k) followed by R_y(π * x_k).

    Immediately following the rotations in each layer, a fixed hybrid entanglement block is applied:
      - First, a star entanglement by applying CZ gates connecting qubit 0 (representing qubit 1 in one-indexing) with all other qubits.
      - Then, a ring entanglement by applying CZ gates between each qubit and its neighbor (with cyclic boundary conditions).

    This design provides an enriched embedding that captures both local and global feature correlations while maintaining
    a non-trainable, linear encoding scheme.
    """
    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 5) -> None:
        """
        Initialize the Variable Overlap Hybrid Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of the number of qubits, the
                            generated code will typically be executed on a 10-qubit simulator.
            layers (int, optional): Number of reuploading layers. Defaults to 8.
            stride (int, optional): Stride for cyclic feature selection. Defaults to 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Variable Overlap Hybrid Entanglement Feature Map.

        The 80-dimensional input vector is reuploaded over multiple layers with variable overlap. For each layer and each qubit,
        the feature index is computed as:
            feature_index = ((layer * stride) + qubit) % 80
        For odd-numbered layers (layer index even in Python, corresponding to one-indexed odd layers),
        the rotations are applied as: R_y(π * x[feature_index]) followed by R_z((π/2) * x[feature_index]).
        For even-numbered layers (layer index odd in Python), the rotation order is reversed:
        R_z((π/2) * x[feature_index]) followed by R_y(π * x[feature_index]).
        After the rotations, a fixed hybrid entanglement block is applied in every layer, which first applies star entanglement
        (CZ gates linking qubit 0 to all other qubits) and then ring entanglement (CZ gates between each qubit and its neighbor).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Loop over each reuploading layer
        for layer in range(self.layers):
            # Apply rotations for each qubit in this layer based on cyclic feature selection with specified stride
            for qubit in range(self.n_qubits):
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]
                
                # For layers with even index (0-indexed) corresponding to odd numbered layers: RY then RZ
                if layer % 2 == 0:
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # For layers with odd index (0-indexed) corresponding to even numbered layers: RZ then RY
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
            
            # Apply hybrid entanglement block:
            # First, star entanglement: Connect qubit 0 with all other qubits
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
            
            # Then, ring entanglement: Connect each qubit to its neighbor with cyclic boundary conditions
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, target])
