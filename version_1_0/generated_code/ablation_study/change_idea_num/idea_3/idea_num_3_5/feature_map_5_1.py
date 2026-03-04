import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MinimalOverlapAlternatingMap(BaseFeatureMap):
    """
    Minimal Overlap Alternating Map feature map.

    This feature map implements a quantum kernel based on an 80-dimensional input that is first
    reordered using a PCA-based permutation to prioritize the most significant features.
    The reordered input is partitioned into 40 fixed pairs so that each qubit consistently receives
    the same two features across layers. For a system with n qubits (default 10 qubits), the 80-dimensional
    input is divided into L = 80/(2*n) layers (default L = 4), where in each layer every qubit is encoded
    via sequential R_z and R_y rotations with angles determined by 2π times the normalized feature values.
    Following the encoding, an entanglement layer is applied that alternates according to the layer index:
      - Odd layers (1-indexed) implement a local ring entanglement (cyclic CNOTs) to capture fine-grained
        adjacent relationships.
      - Even layers implement a global entanglement (fully-connected CNOT network) to capture long-range
        interactions.

    The overall circuit is given by:
      |Φ(x)⟩ = [∏ₗ₌₁ᴸ E(l)] [ ⨂₍q=1₎ⁿ ( R_z(2π x_{π(2q-1 + 2n(l-1))}) R_y(2π x_{π(2q + 2n(l-1))}) ) ] |0⟩,
    where E(l) = U_ring if l is odd and U_global if l is even.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Minimal Overlap Alternating Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer uses 2*n_qubits features from the 80-dimensional input.
                               If None, it is computed as ceil(80/(2*n_qubits)). For n_qubits=10, L=4.
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features based
                                                  on a static PCA transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Determine total number of layers
        if L is None:
            self.L = int(np.ceil(80 / (2 * n_qubits)))  # For 10 qubits, 80/(2*10)=4
        else:
            self.L = L
        
        # Set the static PCA-based permutation
        if permutation is None:
            self.permutation: np.ndarray = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Minimal Overlap Alternating Map feature map.

        The 80-dimensional input vector x is first reordered using the predefined permutation.
        It is then partitioned into 40 fixed pairs. For each layer l (0-indexed), each qubit q is encoded using the pair
        of features at indices:
            idx_rz = 2 * (q + n_qubits * l)
            idx_ry = idx_rz + 1
        The rotations are implemented as:
            R_z(2π * x_reordered[idx_rz]) and R_y(2π * x_reordered[idx_ry])
        After the encoding for the layer, an entanglement operation is applied:
          - If (l + 1) is odd (i.e. l even in 0-indexing), a local ring entanglement is applied via cyclic CNOTs.
          - If (l + 1) is even, a global entanglement layer is applied via a fully-connected CNOT network.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        
        # Reorder input using the static PCA-derived permutation
        x_reordered = x[self.permutation]
        
        # Loop over each layer
        for l in range(self.L):
            # Dual-axis encoding for each qubit using fixed pairs
            for q in range(self.n_qubits):
                pair_index = q + self.n_qubits * l
                idx_rz = 2 * pair_index
                idx_ry = idx_rz + 1
                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q])
                qml.RY(phi=angle_ry, wires=[q])
            
            # Apply entanglement layer based on the layer number (1-indexed)
            if (l % 2) == 0:
                # Odd layers (l+1 odd): apply ring entanglement (cyclic CNOTs)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Even layers: apply global entanglement (fully-connected CNOT network)
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
