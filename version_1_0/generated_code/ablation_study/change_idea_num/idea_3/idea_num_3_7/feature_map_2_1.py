import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StaggeredOverlapFeatureMap(BaseFeatureMap):
    """Staggered Overlap Feature Map.

    This feature map encodes an 80-dimensional input vector into an 8-layer quantum circuit on a 10-qubit system.
    Each layer assigns features to qubits via a cyclic permutation defined by:
      f(l, i) = ((i - 1 + offset * (l - 1)) mod (n_qubits*num_layers)) + 1
    with offset defaulting to 7. Using 0-indexing in the implementation, this becomes:
      feature_index = ((i + offset * layer) mod total_features)
    where total_features = n_qubits * num_layers (80 by default).

    In each layer, every qubit undergoes an R_y rotation with angle = π * x[feature_index].
    To induce entanglement and overlapping feature correlations, an entangler is applied after the rotations:
      - For odd layers (1-indexed odd, corresponding to 0-indexed even layers), a ring of CNOT gates is used.
      - For even layers (1-indexed even, corresponding to 0-indexed odd layers), a ring of CZ gates is used.

    The overall unitary is given by:
      U(x) = ∏_{l=1}^{8} [ U_ent^(l) ⨉ (⊗_{i=1}^{10} R_y(π · x_{f(l,i)}) ) ],
    where U_ent^(l) is the entangling layer chosen based on the layer index.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 7) -> None:
        """Initialize the Staggered Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8, yielding 80 features.
            offset (int, optional): Fixed offset used in the cyclic permutation function. Default is 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.offset: int = offset
        self.total_features: int = self.n_qubits * self.num_layers  # Expected total features (80 by default)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Staggered Overlap Feature Map.

        The 80-dimensional input vector x is encoded into an 8-layer 10-qubit circuit.
        In each layer, for each qubit:
          - A cyclic permutation assigns the feature index as:
                feature_index = ((qubit + offset * layer) mod total_features)
          - An R_y rotation with angle π * x[feature_index] is applied.
          - Depending on the layer index:
              * For odd layers (1-indexed, i.e. layer % 2 == 0 in 0-indexing), a ring of CNOT gates is applied.
              * For even layers (1-indexed, i.e. layer % 2 == 1 in 0-indexing), a ring of CZ gates is applied.

        Args:
            x (np.ndarray): Input data array with shape (total_features,), i.e., ({0},) features.
        """.format(self.total_features)
        
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]})")
        
        # Loop over each layer
        for layer in range(self.num_layers):
            # Data encoding: apply R_y rotations using cyclically permuted features
            for qubit in range(self.n_qubits):
                # Compute 0-indexed feature index using the cyclic permutation:
                # f(l, i) = ((i - 1 + offset*(l - 1)) mod total_features) + 1 in 1-indexed form
                # becomes, with 0-indexing: feature_index = ((qubit + offset * layer) mod total_features)
                feature_index = (qubit + self.offset * layer) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply entangling layer based on layer parity
            # For 1-indexed odd layers (0-indexed even layers), use ring of CNOT gates
            # For 1-indexed even layers (0-indexed odd layers), use ring of CZ gates
            if layer % 2 == 0:
                # Apply ring of CNOT gates
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # Apply ring of CZ gates
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
