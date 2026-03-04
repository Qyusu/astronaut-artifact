import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HybridBlockReuploadingFeatureMapWithEnhancedLadderEntanglement(BaseFeatureMap):
    """Hybrid Block-Reuploading Feature Map with Enhanced Ladder Entanglement.

    This feature map implements a hybrid encoding strategy that combines a composite block mapping with
    a global reuploading stage, followed by an enhanced ladder entangler. The 80-dimensional input is
    utilized in two distinct ways:

      1. Composite Block Mapping (U_B(x)):
         The input vector is partitioned into 10 blocks (each of 8 features), with each block dedicated
         to a distinct qubit. For each qubit, a fixed, non-commuting sequence of eight rotations is applied:
           - For i in {1, 4, 7} (1-indexed): RX
           - For i in {2, 5, 8}: RY
           - For i in {3, 6}  : RZ
         Each rotation uses an angle given by 2π multiplied by the corresponding normalized feature value.

      2. Global Reuploading Stage (U_R(x)):
         The same 80-dimensional input is re-partitioned into 8 layers, each containing 10 features.
         In each layer, every qubit undergoes a uniform sequence of three rotations applied in the fixed order:
           RX, then RY, then RZ, with rotation angles set to 2π times the corresponding input feature.

      3. Enhanced Ladder Entangler (U_E^(enh)):
         Following the encoding stages, an entangler is applied that not only implements a standard ladder
         configuration (i.e. connecting adjacent qubits) but also introduces supplemental links between
         qubits that are separated by one intermediate qubit (e.g., qubit 0 connected to qubit 2).

    The overall unitary is given by:
      U(x) = U_E^(enh) · U_R(x) · U_B(x)
    and the associated kernel is defined as:
      K(x,x') = |⟨0 | U†(x') U(x) | 0⟩|².

    Args:
        BaseFeatureMap: Base feature map class.
    """

    def __init__(self, n_qubits: int = 10, block_size: int = 8, n_layers: int = 8) -> None:
        """Initialize the Hybrid Block-Reuploading Feature Map with Enhanced Ladder Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block in the composite mapping stage. With 10 qubits,
                                         the total number of features used in this stage is n_qubits * block_size (default 80).
            n_layers (int, optional): Number of layers in the global reuploading stage. With 10 qubits per layer,
                                        the total number of features for reuploading is n_layers * n_qubits (default 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.n_layers: int = n_layers
        self.total_block_features: int = self.n_qubits * self.block_size  # Expected to be 80
        self.total_reupload_features: int = self.n_qubits * self.n_layers   # Expected to be 80
        self.scaling: float = 2 * np.pi  # Scale normalized features to rotation angles

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Block-Reuploading Feature Map with Enhanced Ladder Entanglement.
        
        This circuit applies three sequential stages:
          1. Composite Block Mapping (U_B):
             For each qubit, extract a block of 8 features and apply a fixed sequence of rotations:
               - For feature indices where (i+1) is in {1, 4, 7}: apply RX
               - For indices in {2, 5, 8}: apply RY
               - For indices in {3, 6}: apply RZ
          2. Global Reuploading (U_R):
             Partition the input into 8 layers (each of 10 features) and in each layer, apply on every qubit
             the sequence: RX -> RY -> RZ using the corresponding feature.
          3. Enhanced Ladder Entangler (U_E^(enh)):
             Apply a standard ladder entangler with adjacent qubit connections, supplemented with additional
             links between qubits separated by one intermediate qubit.
        
        Note: The same 80-dimensional input is used in both the composite mapping and global reuploading stages,
              but partitioned differently.
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != self.total_block_features or x.shape[0] != self.total_reupload_features:
            raise ValueError(f"Input data must have {self.total_block_features} features, but got {x.shape[0]}.")

        # Stage 1: Composite Block Mapping U_B(x)
        # Partition the input into 10 blocks of 8 features each
        for qubit in range(self.n_qubits):
            block_start = qubit * self.block_size
            block_end = block_start + self.block_size
            block = x[block_start:block_end]
            
            # Apply non-commuting rotation sequence for this qubit
            # The rotation order is defined (1-indexed):
            #   If i in {1, 4, 7} => RX
            #   If i in {2, 5, 8} => RY
            #   If i in {3, 6}    => RZ
            for i, feature in enumerate(block):
                angle = self.scaling * feature
                pos = i + 1  # Convert to 1-indexed for clarity
                if pos in {1, 4, 7}:
                    qml.RX(phi=angle, wires=[qubit])
                elif pos in {2, 5, 8}:
                    qml.RY(phi=angle, wires=[qubit])
                elif pos in {3, 6}:
                    qml.RZ(phi=angle, wires=[qubit])

        # Stage 2: Global Reuploading U_R(x)
        # Partition the input into 8 layers of 10 features each
        for layer in range(self.n_layers):
            for qubit in range(self.n_qubits):
                # Compute index for reuploading: for layer l and qubit j, index = l * n_qubits + j
                idx = layer * self.n_qubits + qubit
                angle = self.scaling * x[idx]
                # Fixed rotation sequence: RX -> RY -> RZ
                qml.RX(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

        # Stage 3: Enhanced Ladder Entangler U_E^(enh)
        # Standard ladder entanglement: Tier 1 - adjacent pairs on even indices
        for qubit in range(0, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])
        # Standard ladder entanglement: Tier 2 - adjacent pairs on odd indices
        for qubit in range(1, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])
        # Supplemental entangling links: Connect qubits separated by one intermediate qubit (q and q+2)
        for qubit in range(0, self.n_qubits - 2):
            qml.CNOT(wires=[qubit, qubit + 2])
