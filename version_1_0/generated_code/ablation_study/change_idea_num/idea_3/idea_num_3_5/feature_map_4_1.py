import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingPCADualAxisMapWith3to1EntanglementRatio(BaseFeatureMap):
    """
    Overlapping PCA Dual-Axis Map with 3:1 Entanglement Ratio

    This feature map implements a quantum kernel based on an 80-dimensional input that has been statically reordered
    using PCA to prioritize features with high variance. The input is segmented using an overlapping sliding window
    so that adjacent layers share boundary features, thereby capturing subtle correlations through redundant encoding.

    Each block of the circuit consists of four layers, where the first three layers perform dual-axis encoding with
    sequential R_z and R_y rotations on each qubit. In these local layers, each qubit encodes two features with rotation
    angles given by 2π times the corresponding (normalized and PCA-reordered) input values. The local encoding in each
    layer is immediately followed by a ring entanglement layer (cyclic CNOT operations) to capture nearby (local)
    correlations.

    After three such local layers within a block, a global entanglement layer is applied using a fully-connected
    CNOT network to integrate long-range dependencies. This leads to a 3:1 entanglement ratio (three local layers, one
    global layer) within each block. For a 10-qubit system and an 80-dimensional input, the default configuration
    is set to 2 blocks, with each block consuming 40 features via an overlapping sliding window (using a stride
    equal to the number of qubits). 

    The overall circuit is given by:

        |Φ(x)⟩ = ∏_{b=1}^{B} [ (∏_{l=1}^{3} ( U_ring ⊗_{q=1}^{n} [ R_z(2π * x_{π(overlap(q,l))})
                                                      R_y(2π * x_{π(overlap(q,l)+1)}) ] ) ) U_global ] |0⟩,

    where B = L/4 is the number of blocks. Here, the overlapping index for a given block b, local layer l (0-indexed), and
    qubit q is computed as:

        index = b * (4 * n_qubits) + l * n_qubits + 2*q

    so that the R_z rotation uses x_reordered[index] and the R_y rotation uses x_reordered[index+1].
    """

    def __init__(self, n_qubits: int = 10, blocks: int = 2, permutation: np.ndarray = None) -> None:
        """
        Initialize the Overlapping PCA Dual-Axis Map with 3:1 Entanglement Ratio feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            blocks (int): Number of blocks. Each block consists of 3 local (ring entanglement) layers followed by 1 global
                          entanglement layer. Default is 2, which with 10 qubits consumes 2*40 = 80 features.
            permutation (np.ndarray, optional): A permutation array of length 80 for statically reordering the input based
                                                  on PCA. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        # Each block consists of 3 local layers (with dual-axis encoding and ring entanglement) and 1 global entanglement layer
        self.local_layers: int = 3
        self.global_layers: int = 1
        
        # Define parameters for the overlapping sliding window:
        self.window_size: int = 2 * n_qubits  # each dual-axis encoding uses 2 features per qubit
        self.stride: int = n_qubits           # overlapping shift between consecutive local layers

        # Set the static PCA-derived permutation; default to identity if not provided
        if permutation is None:
            self.permutation: np.ndarray = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Overlapping PCA Dual-Axis Map with 3:1 Entanglement Ratio feature map.

        The 80-dimensional input vector x is first reordered using the provided permutation (static PCA ordering).
        The reordered input is segmented into overlapping blocks using a sliding window with stride equal to the number
        of qubits. In each block b, three local layers are executed. In local layer l of block b, for each qubit q,
        a dual-axis encoding is applied via an R_z followed by an R_y rotation with angles 2π * x_value, where the
        input index is computed as:

            index = b * (4 * n_qubits) + l * (self.stride) + 2 * q

        After the rotations, a ring entanglement is applied (cyclic CNOT connectivity).
        Following the three local layers, a global entanglement layer is applied across all qubits using a fully-connected
        CNOT network. This pattern is repeated for each block.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        
        # Reorder the input using the provided permutation
        x_reordered: np.ndarray = x[self.permutation]
        
        # Iterate over each block
        for b in range(self.blocks):
            # Process the 3 local layers within the block
            for l in range(self.local_layers):
                # Compute the starting index for the current local layer in block b
                block_offset: int = b * (4 * self.n_qubits)  # each block consumes 4*n_qubits features
                local_offset: int = block_offset + l * self.stride
                
                # Dual-axis encoding for each qubit in this local layer
                for q in range(self.n_qubits):
                    idx: int = local_offset + 2 * q
                    # If feature index is out of bounds, default to 0
                    angle_rz: float = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                    angle_ry: float = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                    qml.RZ(phi=angle_rz, wires=[q])
                    qml.RY(phi=angle_ry, wires=[q])
                
                # Apply local (ring) entanglement: cyclic CNOT connectivity
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # After the 3 local layers in the block, apply global entanglement
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CNOT(wires=[control, target])
