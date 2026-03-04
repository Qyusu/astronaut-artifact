import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Block-Encoded Layered Map feature map.

    This feature map divides an 80-dimensional input into 10 groups of 8 features.
    Each group is encoded via an RY rotation on a corresponding qubit, with the rotation angle
    computed as a fixed linear combination of the group features weighted by predetermined
    coefficients (typically derived from PCA eigenvectors). A fixed scaling factor, gamma,
    ensures that these angles remain within optimal operational ranges. Following the local encoding,
    a ring of entangling controlled-RZ (CRZ) gates is applied between neighboring qubits to fuse
    the locally encoded information into a global quantum state. The process is repeated over L layers
    to enhance the expressiveness of the quantum circuit.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, gamma: float = 0.5, entangle_angle: float = 0.3, coefficients: np.ndarray = None) -> None:
        """Initialize the Block-Encoded Layered Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            gamma (float, optional): Scaling factor for the rotation angles. Defaults to 0.5.
            entangle_angle (float, optional): Fixed angle for the CRZ entangling gates. Defaults to 0.3.
            coefficients (np.ndarray, optional): Fixed coefficients (length 80) used in the linear combination
                of features for each block. If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        
        self.n_qubits: int = n_qubits
        self.L: int = L
        self.gamma: float = gamma
        self.entangle_angle: float = entangle_angle
        
        # Initialize the coefficients if not provided
        if coefficients is None:
            self.coefficients: np.ndarray = np.ones(80)
        else:
            if coefficients.shape != (80,):
                raise ValueError("coefficients must be a 1D numpy array with shape (80,)")
            self.coefficients = coefficients

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Block-Encoded Layered Map quantum circuit feature map.

        The input x (an 80-dimensional numpy array) is divided into 10 blocks (each containing 8 features).
        For each block, an RY gate is applied to the corresponding qubit with a rotation angle computed as:
            angle = gamma * (sum over block of (coefficient * feature value)).
        After the local encoding on all qubits, a ring of entangling CRZ gates is applied between each qubit
        and its neighbor (with the last qubit connected back to the first). This layered process is repeated L times.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Define the number of blocks and features per block
        n_blocks: int = 10
        features_per_block: int = 8

        # Repeat the encoding process for L layers
        for layer in range(self.L):
            # Local encoding: apply RY rotation on each qubit based on its block of features
            for block in range(n_blocks):
                start: int = block * features_per_block
                end: int = start + features_per_block
                # Calculate the weighted sum for the current block
                block_sum: float = 0.0
                for idx in range(start, end):
                    block_sum += self.coefficients[idx] * x[idx]
                angle: float = self.gamma * block_sum
                qml.RY(phi=angle, wires=block)
            
            # Entangling layer: apply controlled RZ gates in a ring connectivity
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CRZ(phi=self.entangle_angle, wires=[qubit, next_qubit])
