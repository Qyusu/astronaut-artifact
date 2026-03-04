import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridLocalEntanglementFeatureMap(BaseFeatureMap):
    """Hybrid Local Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit system.
    The 80 features are uniformly partitioned using a fixed cyclic permutation defined as:

      f(l, i) = (((i - 1) + 7*(l - 1)) mod 80) + 1

    In a 0-indexed implementation (with layer index L = l - 1 and qubit index i from 0 to 9), the feature index is computed as:

      feature_index = (i + 7 * L) mod 80

    Each qubit is then rotated by an R_y gate with an angle equal to π multiplied by the corresponding feature value.
    The entanglement mechanism follows a two-stage hybrid process in each layer:
      - First, a nearest-neighbor entanglement is applied:
          * In odd layers (l odd, i.e. when L is even), a CNOT gate connects qubit i to qubit (i+1) mod 10.
          * In even layers (l even, i.e. when L is odd), a CZ gate connects qubit i to qubit (i+1) mod 10.
      - Second, a fixed secondary CZ coupling is applied to connect each qubit with the qubit two positions ahead (i.e., qubit (i+2) mod 10).
    This hybrid entanglement strategy captures both immediate and slightly longer-range qubit correlations without introducing trainable parameters.
    
    The overall unitary transformation per layer is given by:
      U(x) = ∏ₗ₌₁⁸ [ (∏ᵢ₌₁¹⁰ U_hyb(l, i)) ⋅ (⊗₍ᵢ₌₁₎¹⁰ R_y(π · x_{f(l,i)})) ],
    where U_hyb(l, i) is defined as:
      - For l odd: CNOT(i, (i mod 10)+1) followed by CZ(i, ((i+1) mod 10)+1)
      - For l even: CZ(i, (i mod 10)+1) followed by CZ(i, ((i+1) mod 10)+1)
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 7) -> None:
        """Initialize the Hybrid Local Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (total features = 80).
            offset (int, optional): Fixed cyclic offset for feature indexing. Default is 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.offset: int = offset
        self.total_features: int = self.n_qubits * self.num_layers  # Expected to be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Local Entanglement Feature Map.
        
        The input x is assumed to be an 80-dimensional numpy array containing normalized features.
        For each layer L (0-indexed), the following operations are performed:
          1. Data Encoding: For each qubit i (0-indexed), compute the feature index as
                 feature_index = (i + self.offset * L) % self.total_features
             and apply an R_y rotation with angle = π * x[feature_index].
          2. Hybrid Local Entanglement: 
             - If L is even (corresponding to odd-numbered layers in 1-indexing):
                 * Apply a CNOT gate from qubit i to qubit (i+1) mod n_qubits.
             - If L is odd (even-numbered layers):
                 * Apply a CZ gate from qubit i to qubit (i+1) mod n_qubits.
             - In both cases, apply an additional CZ gate connecting qubit i to qubit (i+2) mod n_qubits to capture secondary correlations.
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process each layer
        for L in range(self.num_layers):
            # Data encoding: apply R_y rotations based on cyclically permuted features
            for i in range(self.n_qubits):
                feature_index = (i + self.offset * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Hybrid Local Entanglement:
            # Primary nearest-neighbor entanglement
            if L % 2 == 0:
                # For odd layers (l odd, L even): use CNOT for primary coupling
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # For even layers (l even, L odd): use CZ for primary coupling
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
            
            # Secondary entanglement: fixed CZ coupling with the qubit two positions ahead
            for i in range(self.n_qubits):
                target = (i + 2) % self.n_qubits
                qml.CZ(wires=[i, target])
