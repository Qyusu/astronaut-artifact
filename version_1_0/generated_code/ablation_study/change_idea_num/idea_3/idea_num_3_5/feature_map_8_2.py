import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedThirdLayerOverlapWith31LocalToGlobalRatio(BaseFeatureMap):
    """
    Fixed Third-Layer Overlap with 3:1 Local-to-Global Ratio feature map.

    This feature map processes an 80-dimensional input that has been statically reordered using a PCA-based permutation
    so that strongly correlated features are adjacent. The reordered input is partitioned into pairs, and each qubit is
    encoded by sequential R_z and R_y rotations with rotation angles given by 2π times the normalized feature values.
    In most layers a non-overlapping segmentation is used, with the feature index function defined as:

         f(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1

    however, in every block of four layers the third layer adopts a one‐feature overlap to capture boundary details:

         f(l, q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1   if l mod 4 = 3

    The entanglement operation alternates in a 3:1 pattern: for layers with l mod 4 in {1, 2, 3} (i.e. layers 1,2,3 of each block),
    local ring entanglement is applied (using cyclic CNOTs), while for layers with l mod 4 = 0 a global entanglement (fully-connected
    CNOT network) is applied.

    The overall circuit is given by:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π · x_{π(f(l,q))})  R_y(2π · x_{π(f(l,q)+1)}) ) ) ] |0⟩,

    where E(l) = U_ring for l mod 4 ∈ {1, 2, 3}, and E(l) = U_global for l mod 4 = 0.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Fixed Third-Layer Overlap with 3:1 Local-to-Global Ratio feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes pairs of features from the 80-dimensional input.
                               If None, it is set to 4, which is suitable for a 10-qubit simulator and an 80-dimensional input.
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features based on
                                                  a PCA transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L if L is not None else 4
        
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if permutation.shape[0] != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Fixed Third-Layer Overlap with 3:1 Local-to-Global Ratio feature map.

        The 80-dimensional input vector x is first reordered using the stored permutation.
        For each layer l (1-indexed) and each qubit q (1-indexed), the feature index is determined by f(l,q):
          - If l mod 4 ≠ 3:
                f(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1
          - If l mod 4 = 3:
                f(l, q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1
        The rotation operations are then applied:
             R_z(2π · x_{π(f(l,q))}) and R_y(2π · x_{π(f(l,q)+1)})
        After encoding, the entanglement operation E(l) is applied:
             - E(l) = U_ring if l mod 4 is in {1,2,3}
             - E(l) = U_global if l mod 4 = 0

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        x_reordered = x[self.permutation]
        
        # Loop over layers (l = 1, 2, ..., L)
        for l in range(1, self.L + 1):
            for q in range(1, self.n_qubits + 1):
                if (l % 4) != 3:
                    # Non-overlapping layer
                    index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # Overlapping layer: shift segmentation window by one feature
                    index_1idx = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1
                # Convert from 1-indexed to 0-indexed
                idx = index_1idx - 1
                angle_rz = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement operation based on layer number
            if (l % 4) == 0:
                # For layers where l mod 4 == 0, apply global entanglement (fully-connected CNOT network)
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # For layers where l mod 4 is 1, 2, or 3, apply local ring entanglement (cyclic CNOTs)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
