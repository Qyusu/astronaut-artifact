import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformAlternationNonOverlapMap(BaseFeatureMap):
    """
    Uniform Alternation Non-Overlap Map feature map.

    This feature map first reorders an 80-dimensional input vector using a PCA-based permutation so that strongly
    correlated features are grouped together. The reordered input is then partitioned into fixed, non-overlapping
    pairs, where each pair of features is assigned to a qubit and encoded via sequential R_z and R_y rotations.
    The rotation angles are given by 2π times the normalized feature values. No overlaps are introduced in the
    segmentation, so each layer uses the standard indexing:

        k(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1

    where l is the layer index (1-indexed) and q is the qubit index (1-indexed). These indices are converted
    to 0-indexing when applied to the input vector. After encoding, an entanglement operation is applied
    according to a uniform alternating schedule: odd-numbered layers apply local ring entanglement (U_ring),
    while even-numbered layers apply global entanglement (U_global).

    The overall quantum feature map is given by:

      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π * x_{π(k(l,q))})  R_y(2π * x_{π(k(l,q)+1)}) ) ) ] |0⟩,

    where E(l) = U_ring for odd layers and U_global for even layers.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Uniform Alternation Non-Overlap Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes 2*n_qubits features from the 80-dimensional input.
                               If None, L is set to ceil(80/(2*n_qubits)). For 10 qubits, this defaults to 4.
            permutation (np.ndarray, optional): A permutation array of length 80 used to reorder the input features based on
                                                  a PCA transformation. If None, the identity permutation is used.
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
        Create the quantum circuit for the Uniform Alternation Non-Overlap Map feature map.

        The 80-dimensional input vector x is first reordered using the stored permutation. For each layer l (1-indexed) and
        for each qubit q (1-indexed), compute the feature index as follows:

            k(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1

        This index is then converted from 1-indexed to 0-indexed, and used to assign rotations:
            R_z(2π * x_{π(k(l,q))}) and R_y(2π * x_{π(k(l,q)+1)})

        After all qubits are encoded in the layer, an entanglement operation is applied. Odd layers use U_ring
        (local ring entanglement via cyclic CNOTs), while even layers use U_global (global entanglement via a fully-
        connected CNOT network).

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        # Reorder x according to the PCA-based permutation
        x_reordered = x[self.permutation]

        # Loop over each layer (l from 1 to L)
        for l in range(1, self.L + 1):
            for q in range(1, self.n_qubits + 1):
                # Compute the 1-indexed feature index for the R_z rotation
                index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                # Convert to 0-indexed indices
                idx_rz = index_1idx - 1
                idx_ry = idx_rz + 1
                # Compute rotation angles with 2π scaling, defaulting to 0 if index is out of bounds
                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)

                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])

            # Apply entanglement for the layer: odd layers use local ring, even layers use global entanglement
            if l % 2 == 1:
                # Local ring entanglement: cyclic CNOTs
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Global entanglement: fully-connected CNOT network
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
