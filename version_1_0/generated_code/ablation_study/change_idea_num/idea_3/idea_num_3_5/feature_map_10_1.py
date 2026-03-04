import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ThresholdBasedOccasionalOverlapWithUniformAlternation(BaseFeatureMap):
    """
    Threshold-Based Occasional Overlap with Uniform Alternation feature map.

    This feature map begins by reordering an 80-dimensional input vector using a static PCA-based permutation,
    ensuring that strongly correlated features are adjacent. The reordered input is partitioned into feature pairs
    so that each qubit is encoded with two features via sequential R_z and R_y rotations, with rotation angles
    given by 2π times the normalized feature values. For each layer l, the average variance (σₗ) of the features in
    the corresponding block (using non-overlapping segmentation) is computed. A threshold function is then defined:
      δ(l) = 1 if σₗ > τ, and 0 otherwise, with the preset threshold τ provided as a hyperparameter.
    If δ(l)=1, a one-feature overlap is introduced by shifting the segmentation window; otherwise, standard
    non-overlapping segmentation is used. Specifically, for layer l and qubit q (with 1-indexing):
      - If δ(l)=0 (non-overlapping):
            f(l, q) = (l-1) * (2n) + 2q - 1
      - If δ(l)=1 (overlap):
            f(l, q) = (l-1) * (2n - 1) + 2q - 1
    These indices (which are 1-indexed) are converted to 0-indexed positions when used to access the reordered input
    vector. After encoding, an entanglement operation E(l) is applied uniformly in an alternating fashion:
      - E(l) = U_ring for odd layers (local ring entanglement via cyclic CNOT gates)
      - E(l) = U_global for even layers (global entanglement via a fully-connected CNOT network)

    Overall, the quantum state is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π·x_{π(f(l,q))}) R_y(2π·x_{π(f(l,q)+1)}) ) ) ] |0⟩.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, tau: float = 0.1, permutation: np.ndarray = None) -> None:
        """
        Initialize the Threshold-Based Occasional Overlap with Uniform Alternation feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes 2*n_qubits features in the standard (non-overlapping) case.
                               If None, L is set to ceil(80/(2*n_qubits)). For 10 qubits, this defaults to 4.
            tau (float, optional): Preset threshold τ for deciding the segmentation strategy. Default is 0.1.
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features based on
                                                  a PCA transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.tau = tau

        # Default total number of layers is based on non-overlapping segmentation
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

        The 80-dimensional input vector x is first reordered using the fixed PCA-based permutation.
        For each layer l (1 ≤ l ≤ L), the corresponding block of features for non-overlapping segmentation is extracted
        from the reordered input. The variance σₗ of this block is computed, and the threshold function δ(l) is set to
        1 if σₗ > τ and to 0 otherwise. Then, for each qubit q (1-indexed) in layer l:
          - If δ(l) = 0 (non-overlapping mode):
                f(l,q) = (l-1) * (2 * n_qubits) + 2q - 1
          - If δ(l) = 1 (overlap mode):
                f(l,q) = (l-1) * (2 * n_qubits - 1) + 2q - 1
        The 1-indexed value f(l,q) is converted to a 0-indexed position when accessing the feature vector.
        Each qubit is then rotated by R_z(2π · x_{π(f(l,q))}) and R_y(2π · x_{π(f(l,q)+1)}).
        Finally, an entanglement operation is applied: odd layers use local ring entanglement (U_ring),
        and even layers use global entanglement (U_global).

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        # Reorder input according to the fixed PCA-based permutation
        x_reordered = x[self.permutation]

        for l in range(1, self.L + 1):
            # Define the block for non-overlapping segmentation
            block_start = (l - 1) * (2 * self.n_qubits)
            block_end = block_start + (2 * self.n_qubits)
            # Get the block, padding with zeros if necessary
            if block_end > total_features:
                block = np.pad(x_reordered[block_start:total_features], (0, block_end - total_features), constant_values=0.0)
            else:
                block = x_reordered[block_start:block_end]
            
            # Compute variance of the block
            sigma_l = np.var(block)
            # Set δ(l) = 1 if variance exceeds threshold τ, else 0
            delta = 1 if sigma_l > self.tau else 0

            # Encode each qubit in layer l
            for q in range(1, self.n_qubits + 1):
                if delta == 0:
                    # Standard non-overlapping segmentation
                    index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # One-feature overlap is introduced
                    index_1idx = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1
                # Convert from 1-indexed to 0-indexed
                idx = index_1idx - 1
                angle_rz = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement: odd layers use U_ring, even layers use U_global
            if l % 2 == 1:
                self._apply_ring_entanglement()
            else:
                self._apply_global_entanglement()
