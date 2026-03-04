import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class AdaptiveConnectivityRotationalReuploadingFeatureMap(BaseFeatureMap):
    """Adaptive Connectivity Rotational Reuploading Feature Map.

    This feature map partitions the 80-dimensional input x into 8 sequential layers, each
    assigning 10 features to 10 qubits. For each layer a fixed permutation is applied to
    reorder the features, so that different qubits encode different parts of the data.
    In odd-numbered layers (1, 3, 5, 7) RY rotations with an angle equal to π*x are applied,
    whereas in even-numbered layers (2, 4, 6, 8) RX rotations with an angle equal to 2π*x are used.
    After the rotations in each layer, a full connectivity entanglement layer is implemented
    by applying controlled-Z (CZ) gates between every pair of qubits.

    The overall quantum state prepared is given by:
        |Φ(x)> = ∏_(l=1)^8 [ U_ent^(l) ∏_(j=1)^10 R_{α(l)} (θ_(l,j)) ] |0>^(⊗10)
    with θ_(l,j) = { π*x_p(l,j)  if l is odd,  2π*x_p(l,j) if l is even } and α(l) corresponding
    to the axis (y for odd layers and x for even layers).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Adaptive Connectivity Rotational Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10).
            n_layers (int): Number of sequential layers (default is 8).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Pre-define fixed permutations for each layer using a cyclic permutation.
        # For layer l, the permutation is obtained by rolling the standard ordering by l places.
        self.permutations = [np.roll(np.arange(n_qubits), shift=layer).tolist() for layer in range(n_layers)]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the Adaptive Connectivity Rotational Reuploading Feature Map.

        The input data x is an 80-dimensional numpy array. It is partitioned into 8 blocks of 10 features,
        and each block is processed in a separate layer using a fixed permutation. Depending on the layer index,
        RY (odd layers) or RX (even layers) rotations are applied. A full entanglement layer using CZ gates
        is then applied across all 10 qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Loop over each layer
        for layer in range(self.n_layers):
            # Determine the slice of 10 features for this layer
            start_index = layer * self.n_qubits
            end_index = (layer + 1) * self.n_qubits
            features_block = x[start_index:end_index]
            
            # Get the fixed permutation for this layer
            permutation = self.permutations[layer]
            
            # Apply single-qubit rotations based on the permuted features
            for qubit in range(self.n_qubits):
                # Map feature to the qubit using the fixed permutation
                feature_val = features_block[permutation[qubit]]
                
                # For odd layers (1-indexed: layer 1,3,5,7), use RY with angle π * feature_val
                # For even layers (2,4,6,8), use RX with angle 2π * feature_val
                if (layer + 1) % 2 == 1:
                    qml.RY(phi=np.pi * feature_val, wires=[qubit])
                else:
                    qml.RX(phi=2 * np.pi * feature_val, wires=[qubit])
            
            # Apply a full connectivity entanglement layer using controlled-Z (CZ) gates
            for i in range(self.n_qubits - 1):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
