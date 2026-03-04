import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformOverlapFixedCNOTFeatureMap(BaseFeatureMap):
    """Uniform Overlap Fixed CNOT Feature Map.

    This feature map segments an 80-dimensional input vector into 8 layers, each encoding 10 features.
    For each layer l (1-indexed) and qubit i (1-indexed), the feature index is determined by a fixed cyclic offset:
      f(l, i) = (((i - 1) + 7 * (l - 1)) mod 80) + 1
    In the implementation using 0-indexing (with layer index L = l - 1 and qubit index i from 0 to 9), this becomes:
      feature_index = (i + 7 * L) mod 80
    Each qubit is encoded via an R_y rotation with an angle equal to π times the corresponding feature value.
    Following the rotations, a fixed local entanglement stage is applied in each layer, where a ring of CNOT gates connects
    each qubit to its nearest neighbor (with the last qubit wrapping around to the first).
    No global entanglement is used.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 7) -> None:
        """Initialize the Uniform Overlap Fixed CNOT Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8, which yields a total of 80 features.
            offset (int, optional): Fixed cyclic offset for feature indexing. Default is 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.offset: int = offset
        self.total_features: int = self.n_qubits * self.num_layers  # Expected to be 80 by default

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The input vector x (of shape (80,)) is divided into 8 layers. In each layer (indexed by L from 0 to 7):
          - For each qubit i (0-indexed from 0 to 9), the feature index is computed as:
              feature_index = (i + offset * L) mod total_features
          - An R_y gate is applied on qubit i with angle = π * x[feature_index].
          - After the rotations, a fixed local entanglement stage is applied via a ring of CNOT gates that connects each qubit
            to its nearest neighbor (with the last qubit wrapping around to the first).
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), i.e., (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process each layer
        for L in range(self.num_layers):
            # Data encoding: apply R_y rotations on each qubit
            for i in range(self.n_qubits):
                feature_index = (i + self.offset * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Fixed local entanglement stage: apply a ring of CNOT gates
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
