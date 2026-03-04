import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiScaleOffsetWithGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Multi-Scale Offset with Global Entanglement Feature Map.
    
    This feature map encodes an 80-dimensional input vector into an 8-layer quantum circuit on a 10-qubit system.
    For each layer l (l = 1,...,8) and qubit i (i = 1,...,10), the feature index is computed using an alternating cyclic
    permutation. In particular, using 1-indexed notation:

      if l is odd: f(l, i) = ((i - 1 + 7*(l - 1)) mod 80) + 1
      if l is even: f(l, i) = ((i - 1 + 11*(l - 1)) mod 80) + 1

    In our 0-indexed implementation (with layer index L = l - 1 and qubit index i' = i - 1), this corresponds to:

      if L is even (i.e., l odd): feature_index = ((i' + 7 * L) mod 80)
      if L is odd (i.e., l even): feature_index = ((i' + 11 * L) mod 80)

    After encoding using an R_y rotation with angle π times the selected feature value, a local entangling layer is
    applied: odd layers (l odd, i.e. L even) use a standard CNOT ring and even layers (l even, i.e. L odd) use a CZ ring.
    Finally, an all-to-all CZ entanglement layer (global entanglement) is applied to mix information across all qubits.

    Note:
      - The input x is assumed to be an 80-dimensional numpy array with features normalized appropriately.
      - The circuit is executed on a 10-qubit simulator, with num_layers = 8 by default.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11) -> None:
        """Initialize the Multi-Scale Offset with Global Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (total features = 80).
            odd_offset (int, optional): Offset multiplier for odd layers (1-indexed odd layers). Default is 7.
            even_offset (int, optional): Offset multiplier for even layers (1-indexed even layers). Default is 11.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.odd_offset: int = odd_offset
        self.even_offset: int = even_offset
        self.total_features: int = self.n_qubits * self.num_layers  # 80 features by default

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The input vector x (of shape (80,)) is encoded over 8 sequential layers.
        For each layer L (0-indexed) and qubit i (0-indexed):
          - If L is even (corresponding to l odd in 1-indexed notation), the feature index is computed as
              feature_index = ((i + odd_offset * L) mod total_features)
          - If L is odd (l even), then the feature index is computed as
              feature_index = ((i + even_offset * L) mod total_features)
          - An R_y rotation is then applied with angle = π * x[feature_index].
          - A local entangling layer follows: a CNOT ring for odd layers (L even) and a CZ ring for even layers (L odd).
        Finally, a global entanglement layer is applied as an all-to-all CZ entangler across all qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (total_features,), i.e., (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]})")
        
        # Process each layer
        for L in range(self.num_layers):
            # Determine the offset multiplier based on layer parity (using 0-indexing)
            if L % 2 == 0:
                multiplier = self.odd_offset  # for l odd (1-indexed)
            else:
                multiplier = self.even_offset  # for l even (1-indexed)
            
            # Apply data encoding: for each qubit, apply an R_y rotation
            for i in range(self.n_qubits):
                feature_index = (i + multiplier * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Local entanglement layer
            if L % 2 == 0:
                # For odd layers (1-indexed odd, i.e., L even): apply a CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # For even layers (1-indexed even, i.e., L odd): apply a CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Global entanglement: all-to-all CZ interactions
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
