import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StandardAlternationWithMinimalOverlapOnCriticalLayers(BaseFeatureMap):
    """
    Standard Alternation with Minimal Overlap on Critical Layers feature map.

    This feature map first reorders an 80-dimensional input vector using a PCA-based permutation so that
    strongly correlated features are grouped together. The reordered vector is then segmented into pairs such
    that each qubit is encoded with two features via sequential R_z and R_y rotations with angles given by
    2π times the normalized feature values. For most layers, a non-overlapping segmentation is used, with the
    feature index function (using 1-indexing) defined as:

       h(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1

    However, for layers where l mod 6 = 0 (i.e. every sixth layer), a one-feature overlap is introduced by
    shifting the segmentation window:

       h(l, q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1

    These indices are then converted to 0-indexed positions when accessing the reordered input. After encoding, an
    entanglement operation is applied uniformly in an alternating pattern: odd-numbered layers use local ring
    entanglement (U_ring) implemented via cyclic CNOT gates, while even-numbered layers use global entanglement
    (U_global) implemented as a fully-connected CNOT network.

    The overall quantum feature map is given by:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π · x_{π(h(l,q))})  R_y(2π · x_{π(h(l,q)+1)}) ) ) ] |0⟩,

    where E(l) = U_ring for odd layers and E(l) = U_global for even layers.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Standard Alternation with Minimal Overlap on Critical Layers feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes pairs of features from the 80-dimensional input.
                               If None, it is computed as ceil(80 / (2 * n_qubits)).
            permutation (np.ndarray, optional): A permutation array of length 80 for reordering the input features based on
                                                  a PCA transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L if L is not None else int(np.ceil(80 / (2 * n_qubits)))
        
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if permutation.shape[0] != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def _apply_ring_entanglement(self) -> None:
        """Apply local ring entanglement using cyclic CNOT gates."""
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

    def _apply_global_entanglement(self) -> None:
        """Apply global entanglement using a fully-connected CNOT network."""
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CNOT(wires=[control, target])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Standard Alternation with Minimal Overlap on Critical Layers feature map.

        The 80-dimensional input vector x is first reordered using the stored permutation. For each layer l (1-indexed) and
        each qubit q (1-indexed), the feature index is computed as follows:

          - If l mod 6 ≠ 0 (non-overlapping layer):
              h(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1
          - If l mod 6 = 0 (overlapping layer):
              h(l, q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1

        These 1-indexed indices are converted to 0-indexed positions when used to access the reordered input vector. Each qubit
        is then encoded by applying an R_z rotation with angle 2π times the corresponding feature followed by an R_y rotation
        with angle 2π times the subsequent feature. After encoding, an entanglement operation is applied: odd layers (l odd)
        use local ring entanglement and even layers (l even) use global entanglement.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        x_reordered = x[self.permutation]

        for l in range(1, self.L + 1):
            for q in range(1, self.n_qubits + 1):
                if (l % 6) != 0:
                    index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    index_1idx = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1
                idx = index_1idx - 1  # convert from 1-indexing to 0-indexing
                angle_rz = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement: odd layers use U_ring, even layers use U_global
            if l % 2 == 1:
                self._apply_ring_entanglement()
            else:
                self._apply_global_entanglement()
