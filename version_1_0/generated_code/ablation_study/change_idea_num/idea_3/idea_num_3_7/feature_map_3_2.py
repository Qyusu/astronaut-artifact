import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiScaleOverlapWithExtendedNeighborCouplingsFeatureMap(BaseFeatureMap):
    """Multi-Scale Overlap with Extended-Neighbor Couplings Feature Map.

    This feature map encodes an 80-dimensional input vector into an 8-layer quantum circuit on a 10-qubit system.
    For each layer l (with l = 1,...,8) and for each qubit i (with i = 1,...,10), the assigned feature is determined
    by a cyclic permutation that alternates the offset based on the layer:

      f(l, i) = ((i - 1 + δ(l) * (l - 1)) mod 80) + 1

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In our 0-indexed implementation, we let L = l - 1
    and i' = i - 1, and compute the feature index as:

      feature_index = (i' + δ * L) mod total_features

    with total_features = n_qubits * num_layers (80 by default), and δ = 7 when L is even (l odd) and δ = 11 when L is odd (l even).

    After feature assignment, each qubit is encoded by an R_y rotation with angle π times the corresponding feature value.
    The local entanglement layer differs by layer parity:
      - For odd layers (l odd, i.e. L even), a standard CNOT ring is applied.
      - For even layers (l even, i.e. L odd), an extended entanglement scheme is used:
            * First, a CZ ring (nearest-neighbor coupling) is applied.
            * Then, additional CZ couplings are applied between qubits that are two and three positions apart,
              capturing second- and third-neighbor correlations.

    Finally, a global all-to-all CZ entanglement layer is applied to mix information across all qubits.

    Note:
      - The input x is expected to be a normalized 80-dimensional numpy array.
      - This circuit is designed for a 10-qubit simulator (n_qubits = 10) and 8 layers by default.
    """
    
    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Multi-Scale Overlap with Extended-Neighbor Couplings Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
            odd_offset (int, optional): Offset multiplier for odd layers (l odd). Default is 7.
            even_offset (int, optional): Offset multiplier for even layers (l even). Default is 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.odd_offset: int = odd_offset
        self.even_offset: int = even_offset
        self.total_features: int = self.n_qubits * self.num_layers  # Expected to be 80 by default

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The input vector x (of shape (80,)) is encoded over 8 sequential layers as follows:
          1. For each layer L (0-indexed) and each qubit i (0-indexed):
             - Determine the offset multiplier:
                   multiplier = odd_offset if L is even (i.e., l odd),
                   multiplier = even_offset if L is odd (i.e., l even).
             - Compute the feature index:
                   feature_index = (i + multiplier * L) mod total_features
             - Apply an R_y rotation on qubit i with angle = π * x[feature_index].
          2. Apply a local entanglement layer based on layer parity:
             - For layers with L even (l odd): apply a standard CNOT ring connecting qubit i with (i+1)%n_qubits.
             - For layers with L odd (l even): 
                   * First, apply a CZ ring (nearest-neighbor coupling).
                   * Then, apply additional CZ couplings between qubits that are two apart (second neighbors).
                   * Finally, apply CZ couplings between qubits that are three apart (third neighbors).
          3. After all layers, apply a global entanglement layer with all-to-all CZ interactions across the 10 qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (total_features,), i.e., (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process each of the layers sequentially
        for L in range(self.num_layers):
            # Choose the appropriate offset: odd_offset for layers where L is even (l odd) and even_offset otherwise
            if L % 2 == 0:
                multiplier = self.odd_offset
            else:
                multiplier = self.even_offset
            
            # Data encoding: apply R_y rotation to each qubit based on the cyclically permuted feature
            for i in range(self.n_qubits):
                feature_index = (i + multiplier * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Local entanglement layer
            if L % 2 == 0:
                # For layers with L even (l odd): apply a standard CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # For layers with L odd (l even): apply an extended entanglement scheme
                # First, apply a CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
                # Second, apply CZ couplings between qubits that are two positions apart (second neighbors)
                for i in range(self.n_qubits):
                    target = (i + 2) % self.n_qubits
                    qml.CZ(wires=[i, target])
                # Third, apply CZ couplings between qubits that are three positions apart (third neighbors)
                for i in range(self.n_qubits):
                    target = (i + 3) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Global entanglement layer: apply all-to-all CZ interactions
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
