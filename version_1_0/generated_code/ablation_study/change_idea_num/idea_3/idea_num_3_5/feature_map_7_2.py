import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PeriodicOverlapAlternatingMapWith1to1Entanglement(BaseFeatureMap):
    """
    Periodic Overlap Alternating Map with 1:1 Entanglement feature map.

    This feature map first reorders an 80-dimensional input vector using a fixed PCA-based permutation so that
    strongly correlated features are grouped together. The reordered features are then partitioned into pairs that
    encode each qubit via sequential R_z and R_y rotations with angles set to 2π times the normalized feature values.
    For most layers, a non-overlapping segmentation is used, meaning that the feature pairs are taken consecutively.
    However, every fourth layer the segmentation window is shifted to produce a one-feature overlap, thereby capturing
    transitional boundary information. The entanglement schedule alternates such that odd-numbered layers implement
    local ring entanglement (using cyclic CNOT gates) and even-numbered layers use global entanglement (a fully-connected
    CNOT network).

    The mapping for layer l (with 1 ≤ l ≤ L) and qubit q (with 1 ≤ q ≤ n) is defined by the index function g(l, q):
      - If l mod 4 ≠ 0 (non-overlapping layer):
          g(l,q) = (l-1)*(2*n) + 2*q - 1
      - If l mod 4 = 0 (overlapping layer):
          g(l,q) = (l-1)*(2*n - 1) + 2*q - 1
    Here, the index g(l,q) is 1-indexed and is used to select the feature for the R_z rotation, with the next feature (g(l,q)+1)
    used for the R_y rotation. The entanglement operation E(l) is given by:
      - E(l) = U_ring if l is odd
      - E(l) = U_global if l is even

    The overall circuit is constructed as:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗₍q=1₎ⁿ ( R_z(2π·x_{π(g(l,q))}) R_y(2π·x_{π(g(l,q)+1)}) ) ] |0⟩.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Periodic Overlap Alternating Map with 1:1 Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes 2*n_qubits features. If None, it is set to 4,
                               which is appropriate for a 10-qubit simulator and an 80-dimensional input.
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features based on.
                                                a PCA transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        # Default number of layers: 4
        self.L = L if L is not None else 4
        
        # Set the static PCA-based permutation; default to the identity permutation
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Periodic Overlap Alternating Map with 1:1 Entanglement feature map.

        The 80-dimensional input vector x is first reordered using the precomputed PCA-based permutation.
        For each layer l (1-indexed), each qubit q (1-indexed) is encoded using a pair of features determined by the index
        function g(l,q). In layers where l mod 4 ≠ 0, g(l,q) = (l-1)*(2*n_qubits) + 2*q - 1,
        and in layers where l mod 4 = 0, g(l,q) = (l-1)*(2*n_qubits - 1) + 2*q - 1.
        These indices are converted to 0-indexed positions when accessing the input vector.
        After encoding, an entanglement operation is applied: local ring entanglement (cyclic CNOTs) for odd layers,
        and global entanglement (fully-connected CNOT network) for even layers.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        # Reorder the input using the provided permutation
        x_reordered = x[self.permutation]
        
        # Loop over layers (l from 1 to L)
        for l in range(1, self.L + 1):
            # Determine the starting index for this layer based on whether it is overlapping
            for q in range(1, self.n_qubits + 1):
                if (l % 4) != 0:
                    # Non-overlapping layer: g(l,q) = (l-1)*(2*n_qubits) + 2*q - 1
                    index_1_indexed = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # Overlapping layer: g(l,q) = (l-1)*(2*n_qubits - 1) + 2*q - 1
                    index_1_indexed = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1

                # Convert 1-indexed index to 0-indexed
                idx = index_1_indexed - 1
                # Get rotation angles for R_z and R_y (using 2π scaling)
                angle_rz = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement operation for layer l
            if l % 2 == 1:
                # Odd layer: local ring entanglement (cyclic CNOTs)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Even layer: global entanglement (fully-connected CNOT network)
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
