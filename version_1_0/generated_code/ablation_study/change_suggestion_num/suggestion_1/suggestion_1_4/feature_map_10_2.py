import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading with Dual Permutations Feature Map.

    This feature map encodes an 80-dimensional input (divided into 8 blocks) into a quantum circuit.
    The circuit execution on a 10-qubit system follows these steps:
      1. Layers 1 to 3: For each of the first 3 blocks (each block with 10 features), apply uniform R_y rotations on all qubits
         with angles given by π*x. Each layer is then followed by a sequential chain of CNOT gates connecting adjacent qubits.
      2. First Permutation (Cyclic): After layer 3, a fixed cyclic permutation is applied. This is implemented by a series of SWAP
         operations that effectively rotate the qubit states by one (i.e. mapping qubit 0→1, 1→2, …, 9→0).
      3. Layers 4 to 6: For the next 3 blocks, the same R_y rotations and CNOT entangling chain are applied.
      4. Second Permutation (Reversal): After layer 6, a fixed reversal permutation is applied by swapping qubits
         in pairs (qubit 0 with 9, 1 with 8, etc.), reversing the order of qubits.
      5. Layers 7 to 8: Finally, the last 2 blocks are encoded using the identical pattern of R_y rotations and CNOT chain.

    The overall operation corresponds to:
      |Φ(x)⟩ = [Layers 7-8] • P_rev • [Layers 4-6] • P_cyc • [Layers 1-3] |0⟩^(⊗10),
    where P_cyc and P_rev denote the cyclic and reversal permutation operators, respectively.
    """
    def __init__(self, n_qubits: int, num_layers: int = 8, cyclic_layer: int = 3, reversal_layer: int = 6, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the Uniform R_y Reuploading with Dual Permutations feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input divided into blocks, n_qubits should match the block size (10).
            num_layers (int, optional): Total number of layers (blocks). Defaults to 8.
            cyclic_layer (int, optional): Layer after which the cyclic permutation is applied. Defaults to 3.
            reversal_layer (int, optional): Layer after which the reversal permutation is applied. Defaults to 6.
            rotation_scale_Ry (float, optional): Scaling factor for the R_y rotations (typically π). Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.cyclic_layer: int = cyclic_layer
        self.reversal_layer: int = reversal_layer
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total number of features must equal num_layers * n_qubits
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Uniform R_y Reuploading with Dual Permutations feature map.

        The circuit is divided into three segments separated by two permutation operations:
          Segment 1 (Layers 1-3):
            - For each layer, apply R_y rotations on every qubit with angles = π * feature value (from the corresponding block).
            - Follow with a chain of CNOT gates connecting qubits in sequence.
          Permutation 1 (Cyclic):
            - Apply a cyclic permutation by sequentially swapping adjacent qubits, effectively rotating the qubit states by one.
          Segment 2 (Layers 4-6):
            - Repeat the R_y rotation and CNOT chain encoding for the next three feature blocks.
          Permutation 2 (Reversal):
            - Apply a reversal permutation by swapping qubits in pairs (qubit 0 with last, 1 with second last, etc.).
          Segment 3 (Layers 7-8):
            - Finally, apply the R_y rotations and CNOT chain for the last two feature blocks.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). Each value is normalized in the range [0, 1].
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # Helper function to apply a single layer (block) of rotations and CNOT chain
        def apply_layer(layer: int) -> None:
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]
            
            # Apply uniform R_y rotations on each qubit
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply a chain of CNOT gates linking qubit i to i+1
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # --- Segment 1: Layers 1 to cyclic_layer (i.e., Layers 1-3) ---
        for layer in range(self.cyclic_layer):
            apply_layer(layer)

        # --- Permutation 1: Apply cyclic permutation ---
        # This cyclic permutation rotates the state by one: mapping qubit 0->1, 1->2, ..., (n_qubits-1)->0
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

        # --- Segment 2: Layers cyclic_layer+1 to reversal_layer (i.e., Layers 4-6) ---
        for layer in range(self.cyclic_layer, self.reversal_layer):
            apply_layer(layer)

        # --- Permutation 2: Apply reversal permutation ---
        # This reversal permutation swaps qubit i with qubit (n_qubits - 1 - i)
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, self.n_qubits - 1 - i])

        # --- Segment 3: Layers reversal_layer+1 to num_layers (i.e., Layers 7-8) ---
        for layer in range(self.reversal_layer, self.num_layers):
            apply_layer(layer)

        # End of feature map circuit. No measurements are performed here.
