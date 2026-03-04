import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformOverlapAlternatingEntanglementFeatureMap(BaseFeatureMap):
    """Uniform Overlap Alternating Entanglement Feature Map.

    This feature map segments an 80-dimensional input vector into 8 layers, each encoding 10 features.
    For each layer l (1-indexed) and qubit i (1-indexed), the feature index is given by:
        f(l, i) = (((i - 1) + 7*(l - 1)) mod 80) + 1
    In a 0-indexed implementation (with layer index L = l - 1 and qubit index i from 0 to 9), this becomes:
        feature_index = (i + 7 * L) mod 80
    Each qubit is then rotated by an R_y gate with an angle equal to π times the corresponding feature value.

    Local entanglement is applied differently depending on the layer:
      - For odd layers (l odd, i.e. L even), a fixed CNOT ring is used (each qubit is entangled with its nearest neighbor,
        with the last qubit wrapping back to the first).
      - For even layers (l even, i.e. L odd), a CZ ring is used instead.

    The overall unitary transformation is:
        U(x) = ∏ₗ₌₁⁸ [ U_ent^(l) ⨉ ( ⊗₍ᵢ₌₁₎¹⁰ R_y(π · x[f(l, i)]) ) ],
    where U_ent^(l) is the CNOT ring for odd layers and the CZ ring for even layers.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 7) -> None:
        """Initialize the Uniform Overlap Alternating Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers (total features = n_qubits * num_layers). Default is 8.
            offset (int, optional): Fixed cyclic offset for feature indexing. Default is 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.offset: int = offset
        self.total_features: int = self.n_qubits * self.num_layers  # Should equal 80 by default

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Overlap Alternating Entanglement Feature Map.

        The input vector x (expected to have shape (80,)) is processed layer by layer. In each layer (indexed by L from 0 to 7):
          - For each qubit i (0-indexed from 0 to 9), compute the feature index as:
                feature_index = (i + self.offset * L) % self.total_features
          - Apply an R_y rotation on qubit i with angle = π * x[feature_index].
          - Apply a local entanglement layer:
              * If L is even (corresponding to an odd layer in 1-indexing), apply a CNOT ring across the qubits.
              * If L is odd (even layer in 1-indexing), apply a CZ ring across the qubits.

        Args:
            x (np.ndarray): Input data array with shape (self.total_features,), i.e., (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Loop over each layer
        for L in range(self.num_layers):
            # Data encoding: apply R_y rotations with angle = π * feature_value
            for i in range(self.n_qubits):
                feature_index = (i + self.offset * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Local entanglement layer:
            if L % 2 == 0:
                # For odd layers (1-indexed odd, L even): apply a CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # For even layers (1-indexed even, L odd): apply a CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
