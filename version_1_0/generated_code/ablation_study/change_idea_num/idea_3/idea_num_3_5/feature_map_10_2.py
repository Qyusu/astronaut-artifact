import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SparseFixedOverlapEverySeventhLayerWithUniformAlternation(BaseFeatureMap):
    """
    Sparse Fixed Overlap Every Seventh Layer with Uniform Alternation feature map.

    This feature map uses a fixed, PCA-based reordering of an 80-dimensional input vector so that strongly correlated
    features are adjacent. The reordered input is partitioned into pairs so that each qubit is encoded via sequential
    R_z and R_y rotations, with angles given by 2π times the normalized feature value. For most layers, a standard
    non-overlapping segmentation is used; however, every seventh layer (i.e. when l mod 7 = 0) introduces a one-feature
    overlap by shifting the segmentation window, thereby reusing a boundary feature to better capture delicate transitions.
    After encoding, the entanglement operation is applied in a uniform alternating fashion: odd-numbered layers
    apply local ring entanglement (U_ring) using cyclic CNOT gates, and even-numbered layers apply global entanglement
    (U_global) via a fully-connected CNOT network.

    The encoding follows the formula (using 1-indexing for layer l and qubit q):

      g(l, q) =
          { (l - 1) * (2n) + 2q - 1,   if l mod 7 ≠ 0
          { (l - 1) * (2n - 1) + 2q - 1, if l mod 7 = 0

    where n is the number of qubits. The qubit then undergoes rotations:
          R_z(2π · x_{π(g(l,q))}) followed by R_y(2π · x_{π(g(l,q)+1)})

    The overall quantum state is constructed as:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π · x_{π(g(l,q))}) R_y(2π · x_{π(g(l,q)+1)}) ) ) ] |0⟩,

    with the entanglement operator defined as:
          E(l) = U_ring   for odd l
          E(l) = U_global for even l
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Sparse Fixed Overlap Every Seventh Layer with Uniform Alternation feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. In the non-overlapping case, each layer encodes 2*n_qubits features.
                               If not specified, L is set to ceil(80 / (2*n_qubits)). For 10 qubits, the default L is 4.
            permutation (np.ndarray, optional): A permutation array of length 80 used to reorder the input features based on
                                                  PCA (to cluster correlated features). If None, the identity permutation is used.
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
        Create the quantum circuit for the Threshold-Based Occasional Overlap with Uniform Alternation feature map.

        The 80-dimensional input vector x is first reordered using the stored PCA-based permutation. For each layer l (with
        1 ≤ l ≤ L) and each qubit q (with 1 ≤ q ≤ n_qubits), the feature index is determined as follows (using 1-indexing):

          if l mod 7 ≠ 0:
              g(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1
          if l mod 7 = 0:
              g(l, q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1

        This value is then converted to a 0-indexed position when fetching features from the reordered input vector.
        Each qubit is encoded by applying an R_z rotation with angle 2π·x_π(index) followed by an R_y rotation with angle
        2π·x_π(index+1). After encoding the qubits for each layer, an entanglement operation is applied: odd layers use
        local ring entanglement (U_ring) via cyclic CNOT gates, while even layers use global entanglement (U_global)
        via a fully-connected CNOT network.

        Args:
            x (np.ndarray): Input data vector with shape (80,). It is assumed that x is pre-normalized to [0, 1].
        """
        total_features = x.shape[0]
        x_reordered = x[self.permutation]

        for l in range(1, self.L + 1):
            for q in range(1, self.n_qubits + 1):
                if (l % 7) != 0:
                    # Non-overlapping segmentation
                    index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # Every seventh layer: introduce a one-feature overlap
                    index_1idx = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1
                # Convert from 1-indexed to 0-indexed index
                idx = index_1idx - 1
                angle_rz = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement based on layer number: odd layers use local ring entanglement, even layers use global entanglement
            if l % 2 == 1:
                self._apply_ring_entanglement()
            else:
                self._apply_global_entanglement()
