import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridOverlappingBlockPermutationMap(BaseFeatureMap):
    """Hybrid Overlapping Block Permutation Map feature map.

    This feature map partitions the 80 input features into 8 blocks per layer. For each layer L (L = 0, …, 7), each block b (b = 0, …, 7) and qubit i (i = 0, …, n_qubits-1), an R_x rotation is applied with an angle determined by:

        θ = 2π × x[ π( (10*b + i + 5*L) mod 80 ) ]

    where π is a fixed permutation that redistributes feature indices. In this implementation, we assume that the input vector x is a 1D NumPy array of length 80 with values normalized to [0, 1] and that the permutation is represented as a 1D NumPy array of length 80 with indices in the range 0 to 79.

    After the rotation layers in each of the n_layers (default 8), a global entanglement operator is applied. This operator is implemented as an all-to-all CZ gate network across the n_qubits (default 10), optionally followed by a Hadamard mixing layer to enhance global correlations.

    The overall circuit transformation is given by:

      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_global ( ⊗₍b=0₎⁷ ⊗₍i=0₎⁹ Rₓ(2π × x[ π((10*b + i + 5*L) mod 80) ] ) ) ] |0⟩^(⊗ n_qubits)

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers to encode the features (default: 8).
        use_hadamard (bool): Flag to optionally apply a Hadamard mixing layer after global entanglement (default: True).
        base_permutation (np.ndarray): A 1D NumPy array of length 80 representing the fixed permutation of feature indices.
                                       If None, a fixed permutation is generated for reproducibility.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, use_hadamard: bool = True, base_permutation: np.ndarray = None) -> None:
        """Initialize the Hybrid Overlapping Block Permutation Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            n_layers (int): Number of layers (default: 8).
            use_hadamard (bool): Whether to apply a Hadamard mixing layer after global entanglement (default: True).
            base_permutation (np.ndarray): Optional 1D array of length 80 for the base permutation. If None, a fixed permutation is generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.n_blocks: int = 8  # The features are partitioned into 8 blocks per layer
        self.total_features: int = 80  # Expected length of the input feature vector
        self.use_hadamard: bool = use_hadamard

        # Initialize the base permutation; if none is provided, generate a reproducible fixed permutation
        if base_permutation is None:
            np.random.seed(42)
            self.base_permutation: np.ndarray = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.base_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Overlapping Block Permutation Map.

        The input x is expected to be a 1D NumPy array of length 80, with each element normalized to the range [0, 1].
        For each layer L (0 ≤ L ≤ 7), the following operations are performed:
          1. For each block b (0 ≤ b ≤ 7) and each qubit i (0 ≤ i ≤ n_qubits-1):
             - Compute the index: idx = (10 * b + i + 5 * L) mod 80.
             - Map the computed index via the fixed base permutation: feature_index = base_permutation[idx].
             - Calculate the rotation angle: angle = 2π × x[feature_index].
             - Apply an R_x rotation on qubit i with the computed angle.
          2. Apply global entanglement via an all-to-all CZ gate network across all qubits.
          3. Optionally, apply a Hadamard mixing layer across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Loop over each layer
        for L in range(self.n_layers):
            # For each block and each qubit, apply the R_x rotation with the designated angle
            for b in range(self.n_blocks):
                for i in range(self.n_qubits):
                    # Compute the raw index using the formula: (10*b + i + 5*L) mod 80
                    idx: int = (10 * b + i + 5 * L) % self.total_features
                    # Determine the feature index via the base permutation
                    feature_index: int = int(self.base_permutation[idx])
                    # Calculate the rotation angle (2π scaling)
                    angle: float = 2 * np.pi * x[feature_index]
                    qml.RX(phi=angle, wires=[i])
            
            # Apply global entanglement: an all-to-all CZ gate network
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
            
            # Optionally, enhance global entanglement with a Hadamard mixing layer
            if self.use_hadamard:
                for wire in range(self.n_qubits):
                    qml.Hadamard(wires=[wire])
