import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SelectiveOverlapWithStandardAlternationMap(BaseFeatureMap):
    """
    Selective Overlap with Standard Alternation Map feature map.

    This feature map first reorders an 80-dimensional input vector using a PCA-based permutation so that
    highly correlated features become adjacent. The reordered input is then segmented into layers. In each layer, 
    the features are partitioned into pairs that are assigned to qubits. Normally, each layer uses non-overlapping
    pairs, where the feature index function f(l, q) is given by:

        f(l, q) = (l - 1) * (2 * n) + 2q - 1,   (for non-overlapping layers)

    However, for layers designated to have a one-feature overlap, the assignment is shifted so that the last feature
    from the previous layer is reused, i.e.,

        f(l, q) = (l - 1) * (2 * n - 1) + 2q - 1,   (for overlapping layers)

    Here, n is the number of qubits, l = 1,...,L is the layer number, and q = 1,...,n is the qubit index.
    After encoding each qubit with sequential R_z and R_y rotations scaled by 2π, an entanglement operation is applied.
    The entanglement alternates with the layer index: odd layers use a local ring entanglement (cyclic CNOT gates), 
    while even layers use a global entanglement pattern (fully-connected CNOT network).

    The overall circuit is:

        |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⨂₍q=1₎ⁿ ( R_z(2π · x_{π(f(l,q))}) R_y(2π · x_{π(f(l,q)+1)}) ) ] |0⟩,

    where E(l) = U_ring for odd l and U_global for even l.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, overlap_layers: list = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Selective Overlap with Standard Alternation Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer uses a number of features determined by whether it overlaps.
                               If not provided, for 10 qubits and 80 features, the default non-overlapping L would be 4.
                               Note: Overlapping layers consume one fewer new feature per layer.
            overlap_layers (list, optional): A list of layer numbers (1-indexed) that should employ a one-feature overlap.
                                             If None, a default is set to [2] if L >= 2, else empty.
            permutation (np.ndarray, optional): A permutation array of length 80 to reorder the input features based on PCA.
                                                If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set total number of layers; default to 4 if not provided
        if L is None:
            self.L: int = 4
        else:
            self.L = L
        
        # Set overlapping layers; default to [2] if L >= 2
        if overlap_layers is None:
            self.overlap_layers = [2] if self.L >= 2 else []
        else:
            self.overlap_layers = overlap_layers
        
        # Set the static PCA-based permutation; default to identity if not provided
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Selective Overlap with Standard Alternation Map feature map.

        The input x (of shape (80,)) is first reordered using the provided permutation. Then, for each layer l
        (with l = 1,...,L), each qubit q (q = 1,...,n_qubits) is encoded using a pair of features determined by
        the index function f(l, q). For non-overlapping layers, f(l, q) = (l-1)*(2*n_qubits) + 2q - 1, while for
        overlapping layers, f(l, q) = (l-1)*(2*n_qubits - 1) + 2q - 1. The rotations are applied as:
            R_z(2π · x_{π(index)}) and R_y(2π · x_{π(index+1)})
        After encoding the qubits in a layer, an entanglement operation is applied:
            - For odd layers (l odd): a local ring entanglement (cyclic CNOTs)
            - For even layers (l even): a global entanglement (fully-connected CNOT network)

        If any computed feature index exceeds the available features, a default value of 0.0 is used.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        # Reorder x according to the static PCA-derived permutation
        x_reordered: np.ndarray = x[self.permutation]
        
        # Loop over layers (using 1-indexing for clarity, but l_idx from 0 to L-1 in code)
        for l_idx in range(self.L):
            layer_number = l_idx + 1
            # Determine the feature offset function based on whether the layer is overlapping
            if layer_number in self.overlap_layers:
                # Overlapping layer: reuse one feature at the boundary
                # f(l, q) = (l-1)*(2*n_qubits - 1) + 2q - 1
                def f(q):
                    return (layer_number - 1) * (2 * self.n_qubits - 1) + 2 * q - 1
            else:
                # Non-overlapping layer: f(l, q) = (l-1)*(2*n_qubits) + 2q - 1
                def f(q):
                    return (layer_number - 1) * (2 * self.n_qubits) + 2 * q - 1
            
            # Encode each qubit in this layer
            for q_idx in range(self.n_qubits):
                # Use 1-indexing for q in the formula
                q_number = q_idx + 1
                index = f(q_number)
                idx_rz = index
                idx_ry = index + 1
                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q_idx])
                qml.RY(phi=angle_ry, wires=[q_idx])
            
            # Apply entanglement layer E(l)
            # If layer_number is odd, use local ring entanglement; if even, use global entanglement
            if layer_number % 2 == 1:
                # Local ring entanglement: cyclic CNOTs
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Global entanglement: fully-connected CNOT
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
