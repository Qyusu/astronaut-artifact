import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CalibratedFixedSparseOverlapWithEnhancedGlobalEmphasis(BaseFeatureMap):
    """
    Calibrated Fixed Sparse Overlap with Enhanced Global Emphasis feature map.

    This feature map implements a quantum kernel based on an 80-dimensional input that is first
    statically reordered using a PCA-based permutation so that strongly correlated features are grouped together.
    The reordered features are partitioned into pairs that are normally encoded in a non-overlapping manner via sequential
    R_z and R_y rotations (with angles 2π times the normalized feature values). However, every sixth layer uses a
    fixed one-feature overlap (by shifting the segmentation window) to capture boundary interactions. In addition,
    when a layer follows an overlapping layer (i.e. when the previous layer was an overlapping layer), an enhanced global
    entanglement operation is applied, realized as a compound global layer (i.e. two consecutive rounds of fully-connected
    CNOTs) that are designed to incorporate fixed error mitigation components (for instance, Bit Flip Tolerance).

    The encoding for layer l (with l starting at 1) and qubit q (with q from 1 to n) is determined by the index function h(l,q):
      - If l mod 6 ≠ 0 (non-overlapping layer):
          h(l,q) = (l-1)*(2*n) + 2*q - 1
      - If l mod 6 = 0 (overlapping layer):
          h(l,q) = (l-1)*(2*n - 1) + 2*q - 1
    The qubit is then rotated as follows:
          R_z(2π · x_{π(h(l,q))}) and R_y(2π · x_{π(h(l,q)+1)})

    The entanglement operation, E'(l), is defined by:
      - If l > 1 and the previous layer was overlapping (i.e. (l-1) mod 6 == 0), then apply a compound global entanglement:
            U_global ∘ U_global
      - Otherwise, if l is odd, apply a local ring entanglement using cyclic CNOTs (U_ring),
      - If l is even, apply a global entanglement using a fully-connected CNOT network (U_global).

    The overall map is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E'(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π·x_{π(h(l,q))}) R_y(2π·x_{π(h(l,q)+1)}) ) ) ] |0⟩.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Calibrated Fixed Sparse Overlap with Enhanced Global Emphasis feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes a set of feature pairs from the 80-dimensional input.
                               If None, it is set to 4, which is appropriate for a 10-qubit simulator and an 80-dimensional input.
            permutation (np.ndarray, optional): A permutation array of length 80 used to reorder the input features based on PCA.
                                                If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L if L is not None else 4
        
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def _apply_ring_entanglement(self) -> None:
        """Apply a local ring entanglement via cyclic CNOT gates."""
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

    def _apply_global_entanglement(self) -> None:
        """Apply a global entanglement operator using a fully-connected CNOT network."""
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CNOT(wires=[control, target])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Calibrated Fixed Sparse Overlap with Enhanced Global Emphasis feature map.

        The 80-dimensional input vector x is first reordered using the stored permutation. For each layer l (1 ≤ l ≤ L),
        each qubit q (1 ≤ q ≤ n_qubits) is encoded with two sequential rotations. The feature index is determined by the
        function h(l,q), which is defined as follows:
          - If l mod 6 ≠ 0: h(l,q) = (l-1) * (2*n_qubits) + 2*q - 1
          - If l mod 6 = 0: h(l,q) = (l-1) * (2*n_qubits - 1) + 2*q - 1
        These indices are 1-indexed and are converted to 0-indexed when accessing the feature vector.

        After encoding, the entanglement operation E'(l) is applied:
          - If l > 1 and (l-1) mod 6 == 0, apply compound global entanglement (i.e., two successive rounds of global entanglement),
          - Otherwise, if l is odd, apply local ring entanglement,
          - If l is even, apply global entanglement.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        total_features = x.shape[0]
        x_reordered = x[self.permutation]  # Reorder features based on PCA

        for l in range(1, self.L + 1):
            # For each layer, encode each qubit
            for q in range(1, self.n_qubits + 1):
                if (l % 6) != 0:
                    # Non-overlapping layer
                    index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # Overlapping layer with one-feature overlap
                    index_1idx = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1
                # Convert 1-indexed index to 0-indexed
                idx_rz = index_1idx - 1
                idx_ry = idx_rz + 1

                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)

                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement based on layer index
            if l > 1 and ((l - 1) % 6 == 0):
                # If the previous layer was an overlapping layer, apply enhanced global entanglement
                self._apply_global_entanglement()
                self._apply_global_entanglement()
            else:
                if l % 2 == 1:
                    self._apply_ring_entanglement()
                else:
                    self._apply_global_entanglement()
