import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SlightOverlapAlternatingMap(BaseFeatureMap):
    """
    Slight Overlap Alternating Map feature map.

    This feature map implements a quantum kernel based on an 80-dimensional input that is first reordered using
    a PCA-based permutation to prioritize the most significant features. The reordered input is then segmented
    into layers with a slight overlap: for each layer l (with l starting at 1), the feature assignment begins at
    index f(l) = (l-1)(2*n - 1) + 1, so that the last feature from the previous layer is reused in the current layer.
    Within each layer, the input is partitioned into fixed pairs so that each qubit encodes two features via sequential
    R_z and R_y rotations, with rotation angles set to 2π times the corresponding normalized feature values.

    After encoding, an entanglement operation is applied on each layer. The entanglement alternates as follows:
      - For odd-numbered layers (l = 1, 3, ...), a local ring entanglement is used (implemented with cyclic CNOT gates).
      - For even-numbered layers (l = 2, 4, ...), a global entanglement is applied (implemented via a fully-connected CNOT network).

    The overall circuit is given by:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗₍q=1₎ⁿ ( R_z(2π · x_{π((l-1)(2n-1) + 2q - 1)})
                                          R_y(2π · x_{π((l-1)(2n-1) + 2q)}) ) ] |0⟩,

    where E(l) = U_ring if l is odd and U_global if l is even.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Slight Overlap Alternating Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer uses (2*n_qubits - 1) new features (with a one-feature overlap).
                               If None, it is computed as floor((80 - 1) / (2*n_qubits - 1)).
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features based on
                                                  a static PCA transformation. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if L is None:
            self.L = int(np.floor((80 - 1) / (2 * n_qubits - 1)))
        else:
            self.L = L
        
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Slight Overlap Alternating Map feature map.

        The 80-dimensional input vector x is first reordered using the provided permutation.
        For each layer l (with 0-index corresponding to l+1 in the 1-indexed formulation), each qubit q (0-indexed) is
        encoded by applying an R_z rotation followed by an R_y rotation with rotation angles determined by 2π times the
        corresponding feature value. The feature indices for qubit q in layer l are computed as:
          idx_rz = l * (2*n_qubits - 1) + 2*q
          idx_ry = idx_rz + 1
        After encoding, the entanglement operation E(l) is applied:
          - If (l+1) is odd (i.e. l is even), a local ring entanglement (cyclic CNOTs) is used.
          - If (l+1) is even, a global entanglement (fully-connected CNOT network) is applied.
        """
        total_features = x.shape[0]
        x_reordered = x[self.permutation]
        
        for l in range(self.L):
            # Dual-axis encoding for each qubit in layer l
            for q in range(self.n_qubits):
                idx_rz = l * (2 * self.n_qubits - 1) + 2 * q
                idx_ry = idx_rz + 1
                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q])
                qml.RY(phi=angle_ry, wires=[q])
            
            # Apply entanglement based on layer number (using 1-indexing):
            # If (l+1) is odd --> local ring entanglement; if even --> global entanglement
            if (l % 2) == 0:
                # Local ring entanglement (cyclic CNOTs)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Global entanglement (fully-connected CNOT network)
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
