import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedThirdLayerOverlapWith2to1EntanglementCycle(BaseFeatureMap):
    """
    Fixed Third-Layer Overlap with 2:1 Entanglement Cycle feature map.

    This feature map processes an 80-dimensional input that has been statically reordered via a PCA-based permutation,
    grouping strongly correlated features together. The reordered input is segmented into pairs, so that each qubit
    encodes two features using sequential R_z and R_y rotations (with rotation angles given by 2π times the normalized
    feature values). For layers that are not multiples of three, a non-overlapping segmentation is used:

         f(l, q) = (l - 1) * (2 * n_qubits) + 2q - 1

    However, for layers that are multiples of three (i.e. l mod 3 = 0), the segmentation window is shifted to
    produce a one-feature overlap, i.e.,

         f(l, q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1

    After encoding, an entanglement operation is applied on each layer. In layers where l mod 3 ≠ 0, a local ring
    entanglement (U_ring) is applied using cyclic CNOT gates; in layers where l mod 3 = 0, a global entanglement
    (U_global) is applied via a fully-connected CNOT network.

    Overall, the feature map is defined as:

        |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π · x_{π(f(l,q))}) R_y(2π · x_{π(f(l,q)+1)}) ) ) ] |0⟩,

    where the index function f(l, q) and the entanglement operator E(l) are defined as above.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Fixed Third-Layer Overlap with 2:1 Entanglement Cycle feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes feature pairs from the 80-dimensional input.
                               If None, it is set to 4 (which works well for a 10-qubit simulator).
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features based on PCA.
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

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Fixed Third-Layer Overlap with 2:1 Entanglement Cycle feature map.

        The 80-dimensional input vector x is reordered according to the stored permutation. For each layer l (1-indexed)
        and each qubit q (1-indexed), the feature index is determined by the function f(l,q):

            If l mod 3 ≠ 0:
                f(l,q) = (l - 1) * (2 * n_qubits) + 2q - 1
            If l mod 3 = 0:
                f(l,q) = (l - 1) * (2 * n_qubits - 1) + 2q - 1

        These indices (originally 1-indexed) are converted to 0-indexed positions when accessing x. Each qubit is then
        rotated by R_z(2π · x_{π(f(l,q))}) followed by R_y(2π · x_{π(f(l,q)+1)}). After encoding, an entanglement
        operation is applied: a local ring entanglement (cyclic CNOTs) if l mod 3 ≠ 0, and a global entanglement (fully-
        connected CNOT network) if l mod 3 = 0.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features = x.shape[0]
        # Reorder the input features using the PCA-based permutation
        x_reordered = x[self.permutation]
        
        for l in range(1, self.L + 1):
            for q in range(1, self.n_qubits + 1):
                if (l % 3) != 0:
                    # Non-overlapping layer
                    index_1idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # Overlapping layer: shift the segmentation window by one feature
                    index_1idx = (l - 1) * (2 * self.n_qubits - 1) + 2 * q - 1
                # Convert from 1-indexed to 0-indexed
                idx = index_1idx - 1
                # Determine rotation angles with 2π scaling; use 0.0 if index is out of range
                angle_rz = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement layer E(l)
            if (l % 3) != 0:
                # For layers not divisible by 3, apply local ring entanglement (cyclic CNOTs)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # For layers divisible by 3, apply global entanglement (fully-connected CNOT network)
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
