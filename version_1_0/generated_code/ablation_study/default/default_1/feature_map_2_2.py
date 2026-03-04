import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LadderEntangledCompositeBlockMap(BaseFeatureMap):
    """Ladder-Entangled Composite Block Map feature map class.

    This feature map divides the 80-dimensional PCA-reduced input into 10 blocks (each of 8 features) and maps
    each block to a distinct qubit. For each qubit, a series of eight RZ rotations is applied sequentially with
    rotation angles given by 2π multiplied by the corresponding normalized feature value. This ensures that the
    influence of every individual feature is preserved. 

    Following the rotation block, a ladder entanglement structure is applied to correlate the qubits. In the first
    entangling layer, pairs of adjacent qubits (e.g., qubits 0-1, 2-3, etc.) are connected via CNOT gates. In the
    second entangling layer, the interstitial pairs (e.g., qubits 1-2, 3-4, etc.) are connected. This two-tier
    ladder entangler is designed to capture fine-grained feature interactions in a robust manner. 

    Note: Additional noise mitigation strategies (such as Bit Flip Tolerance protocols) can be implemented on top of
    this structure in real hardware scenarios, though they are not included in this core implementation.

    Kernel formula:
      K(x,x') = |⟨0| (∏_{b=1}^{B} U_{E,ladder}^{(b)} U_{B}^{(b)}(x))^† (∏_{b=1}^{B} U_{E,ladder}^{(b)} U_{B}^{(b)}(x)) |0⟩|^2
    where
      U_{B}^{(b)}(x) = ⊗_{q=1}^{10} (∏_{i=1}^{8} R_z(2π · x_{8(q-1)+i}))
      U_{E,ladder}^{(b)} represents the ladder entangler constructed via CNOT gates.

    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, n_qubits: int = 10, block_size: int = 8) -> None:
        """Initialize the Ladder-Entangled Composite Block Map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per qubit (block). With 10 qubits, the total number of features
                                          is n_qubits * block_size (default 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = self.n_qubits * self.block_size
        self.scaling: float = 2 * np.pi  # Scaling factor to convert normalized input to rotation angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Ladder-Entangled Composite Block Map.
        
        The 80-dimensional input vector is partitioned into 10 blocks of 8 features each. Each block is assigned
        to a distinct qubit where a sequence of eight RZ rotations is applied. Following the rotations, a two-tier
        ladder entangler is implemented. The first entangling layer applies CNOT gates between adjacent qubit pairs
        (0-1, 2-3, 4-5, etc.), and the second entangling layer connects the interstitial qubit pairs (1-2, 3-4, etc.).
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Apply block rotations: each qubit gets its own block of 8 features
        for qubit in range(self.n_qubits):
            start = qubit * self.block_size
            end = start + self.block_size
            block = x[start:end]
            
            # Sequentially apply eight RZ rotations on the qubit
            for feature in block:
                angle = self.scaling * feature
                qml.RZ(phi=angle, wires=[qubit])

        # Ladder entanglement structure:
        # First entangling layer: Connect pairs of adjacent qubits (e.g., 0-1, 2-3, 4-5, ...)
        for qubit in range(0, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])

        # Second entangling layer: Connect interstitial qubits (e.g., 1-2, 3-4, 5-6, ...)
        for qubit in range(1, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])
