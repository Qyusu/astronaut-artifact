import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridOverlapEntanglementNetworkWithExtendedLocalEmphasis(BaseFeatureMap):
    """
    Hybrid Overlap Entanglement Network with Extended Local Emphasis feature map.

    This feature map implements a quantum kernel based on an 80-dimensional input that is first pre-ordered
    using an offline static PCA transformation (via a provided permutation) to establish a fixed feature ranking.
    The reordered input is then partitioned using an overlapping sliding window, so that boundary features
    are redundantly encoded across adjacent blocks, thereby capturing fine-grained and contextual correlations.

    Within each block, every qubit is encoded using dual-axis operations: an R_z rotation followed by an R_y rotation,
    with rotation angles set to 2π multiplied by the corresponding normalized feature values. The block is then
    processed by a hybrid entanglement network that consists of an extra ring entanglement layer (to reinforce
    local coherence), two standard ring entanglement layers (to further process local interactions), and a global
    entanglement layer (to integrate information non-locally across all qubits).

    The overall circuit is given by:

      |Φ(x)⟩ = ∏₍b=1₎ᴮ [ U_ring-extra • (U_ring)² • U_global • ⨂₍q=1₎ⁿ ( R_z(2π·x_{π(overlap(q,b))}) R_y(2π·x_{π(overlap(q,b)+1)}) ) ] |0⟩,

    where the overlapping index for block b and qubit q is computed using a sliding window defined by a window size
    (fixed to 2·n_qubits) and a stride (defaulting to n_qubits), and B is determined by how many such windows
    cover the 80 features.
    """

    def __init__(self, n_qubits: int = 10, blocks: int = None, stride: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Hybrid Overlap Entanglement Network with Extended Local Emphasis feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            blocks (int, optional): Total number of blocks. Each block processes an overlapping window of features.
                                     If None, it is computed based on the input dimension, window size, and stride.
            stride (int, optional): The overlapping stride for the sliding window. Default is n_qubits.
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features
                                                  based on a static PCA transformation. If None, the identity
                                                  permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Each qubit encodes 2 features via R_z and R_y, so the window size is fixed to 2 * n_qubits.
        self.window_size: int = 2 * n_qubits
        # Set stride default to n_qubits if not provided
        self.stride: int = stride if stride is not None else n_qubits
        
        # Determine the number of blocks if not provided
        # The blocks are computed such that the sliding window of size 'window_size' moves by 'stride'
        # and covers 80 features: blocks = floor((80 - window_size) / stride) + 1
        if blocks is None:
            self.blocks: int = int(np.floor((80 - self.window_size) / self.stride)) + 1
        else:
            self.blocks: int = blocks
        
        # Set the static PCA-derived permutation; default to identity if not provided
        if permutation is None:
            self.permutation: np.ndarray = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Overlap Entanglement Network with Extended Local Emphasis feature map.

        The 80-dimensional input vector x is first reordered using the provided permutation. It is then segmented using an
        overlapping sliding window of fixed size (2*n_qubits) and a defined stride. For each block b, each qubit q
        is encoded via sequential R_z and R_y rotations with rotation angles 2π times the corresponding feature values
        taken from the sliding window. Subsequently, the block undergoes a hybrid entanglement sequence consisting of:
          1. A global entanglement layer (fully-connected CNOT network),
          2. Two standard ring entanglement layers (cyclic CNOT connectivity), and
          3. An extra ring entanglement layer (cyclic CNOT connectivity) for extended local emphasis.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        # Reorder input using the static PCA-derived permutation
        x_reordered: np.ndarray = x[self.permutation]

        # Process each block
        for b in range(self.blocks):
            # Compute the starting index of the sliding window for block b
            block_offset: int = b * self.stride
            
            # Data encoding: apply dual-axis rotations for each qubit in the block
            for q in range(self.n_qubits):
                # For qubit q, use two consecutive features from the window
                idx: int = block_offset + 2 * q
                angle_rz: float = 2 * np.pi * (x_reordered[idx] if idx < total_features else 0.0)
                angle_ry: float = 2 * np.pi * (x_reordered[idx + 1] if (idx + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q])
                qml.RY(phi=angle_ry, wires=[q])
            
            # Apply global entanglement layer (fully-connected CNOT network)
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CNOT(wires=[control, target])

            # Apply two standard ring entanglement layers (cyclic CNOT connectivity)
            for _ in range(2):
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # Apply extra ring entanglement layer for extended local emphasis
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
