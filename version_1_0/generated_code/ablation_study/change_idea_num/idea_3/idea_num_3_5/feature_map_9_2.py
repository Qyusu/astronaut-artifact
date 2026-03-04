import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FrequentThirdLayerOverlapWithStandardAlternation(BaseFeatureMap):
    """
    Frequent Third-Layer Overlap with Standard Alternation feature map.

    This feature map implements a quantum kernel where an 80-dimensional input vector is first
    reordered using a PCA-based permutation so that strongly correlated features are grouped together.
    The reordered vector is then segmented into pairs, with each qubit encoding two features via sequential
    R_z and R_y rotations (angles scaled by 2π times the normalized feature values).

    In most layers the segmentation is non-overlapping, with the feature index function (1-indexed) given by:

        h(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1

    However, in every third layer (i.e. when l mod 3 = 0) the segmentation window is shifted to provide a one-feature
    overlap, so that

        h(l, q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1

    (Here, n_qubits is the number of qubits, and l and q use 1-indexing.) The computed index is then converted to 0-indexing
    when accessing the input vector.

    After encoding, an entanglement operation is applied uniformly in an alternating manner: odd-numbered layers
    apply a local ring entanglement (U_ring) achieved with cyclic CNOT gates, while even-numbered layers apply a global
    entanglement (U_global) implemented as a fully-connected CNOT network.

    Overall, the quantum state is given by:

        |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ [ R_z(2π · x_{π(h(l,q))}) R_y(2π · x_{π(h(l,q)+1)}) ] ) ] |0⟩,

    where E(l) = U_ring for odd l and E(l) = U_global for even l.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Frequent Third-Layer Overlap with Standard Alternation feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes pairs of features from the 80-dimensional input.
                               If None, it is computed as ceil(80 / (2 * n_qubits)). For n_qubits = 10, the default L is 4.
            permutation (np.ndarray, optional): A permutation array of length 80 used to reorder the input features based on
                                                  PCA. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if L is None:
            self.L = int(np.ceil(80 / (2 * n_qubits)))
        else:
            self.L = L

        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if permutation.shape[0] != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Frequent Third-Layer Overlap with Standard Alternation feature map.

        The 80-dimensional input vector x is first reordered using the stored permutation. Then for each layer l (1-indexed)
        and for each qubit q (1-indexed), the feature index is computed by:

            if l mod 3 ≠ 0:
                h(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1
            else:
                h(l, q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1

        This value is used to pick the corresponding feature for the R_z rotation, with the next feature used for the R_y rotation.
        After encoding in each layer, an entanglement operation is applied: odd layers use local ring entanglement (cyclic CNOTs)
        and even layers use global entanglement (a fully-connected CNOT network).

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        # Reorder the input features based on the static PCA-derived permutation
        x_reordered = x[self.permutation]

        for l in range(1, self.L + 1):
            for q in range(1, self.n_qubits + 1):
                if (l % 3) != 0:
                    # Non-overlapping segmentation
                    index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # Every third layer: use one-feature overlap by shifting the window
                    index_1idx = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1

                # Convert 1-indexed index to 0-indexed
                idx = index_1idx - 1
                angle_rz = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement operation for layer l
            if (l % 2) == 1:
                # Odd layers: local ring entanglement via cyclic CNOT gates
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Even layers: global entanglement via a fully-connected CNOT network
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
