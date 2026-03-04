import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimpleAlternatingDualAxisMap(BaseFeatureMap):
    """
    Simple Alternating Dual-Axis Map feature map.

    This feature map applies a static PCA-based reordering to an 80-dimensional input vector to prioritize the most
    significant features. The reordered features are partitioned into fixed, non-overlapping pairs so that each qubit
    consistently receives the same two features in every layer. Each qubit is then encoded via sequential R_z and
    R_y rotations, with rotation angles given by 2π times the corresponding normalized feature values.

    The circuit is constructed over L layers, where L is computed as 80 / (2 * n_qubits) if not provided (defaulting
    to 4 for a 10-qubit simulator). After the single-qubit rotations in each layer, an entanglement operation E(l)
    is applied. The entanglement alternates between a local ring entanglement (cyclic CNOT network) for odd layers
    and a global entanglement (fully-connected CNOT network) for even layers.

    The overall mapping is given by:

        |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗₍q=1₎ⁿ ( R_z(2π · x_{π(2q-1 + 2n(l-1))}) R_y(2π · x_{π(2q + 2n(l-1))}) ) ] |0⟩,

    where E(l) = U_ring for odd l and U_global for even l.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Simple Alternating Dual-Axis Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer uses 2*n_qubits features from the 80-dimensional input.
                               If None, it is computed as ceil(80/(2*n_qubits)). For n_qubits=10, L=4.
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features based on
                                                  a static PCA transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits

        # Determine the total number of layers; default L = ceil(80 / (2 * n_qubits))
        if L is None:
            self.L = int(np.ceil(80 / (2 * n_qubits)))
        else:
            self.L = L

        # Set the static PCA-based permutation; use identity if none provided
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Simple Alternating Dual-Axis Map feature map.

        The 80-dimensional input vector x is first reordered using the provided permutation. It is then partitioned into 40
        fixed pairs (each pair corresponding to one qubit per layer). For each layer l (0-indexed), each qubit q is
        encoded by applying an R_z rotation with angle 2π * x_reordered[idx_rz] followed by an R_y rotation with angle 2π *
        x_reordered[idx_ry], where:
            idx_rz = 2 * (q + l * self.n_qubits)
            idx_ry = idx_rz + 1
        After the rotations in each layer, an entanglement operation is applied:
          - For layers where (l + 1) is odd (i.e. l is even in 0-indexing), a local ring entanglement is applied via
            cyclic CNOT gates.
          - For layers where (l + 1) is even, a global entanglement is applied via a fully-connected CNOT network.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]

        # Reorder input using the static PCA-derived permutation
        x_reordered = x[self.permutation]

        # Loop over each layer
        for l in range(self.L):
            # Dual-axis encoding for each qubit in this layer
            for q in range(self.n_qubits):
                pair_index = q + l * self.n_qubits
                idx_rz = 2 * pair_index
                idx_ry = idx_rz + 1
                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q])
                qml.RY(phi=angle_ry, wires=[q])

            # Apply entanglement based on the layer number (using 1-indexing for E(l))
            if (l % 2) == 0:
                # For odd layers (l+1 odd), apply local ring entanglement via cyclic CNOT gates
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # For even layers, apply global entanglement via a fully-connected CNOT network
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
