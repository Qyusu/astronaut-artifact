import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class StandardUniformAlternatingFeatureMapWithHybridEntanglement(BaseFeatureMap):
    """Standard Uniform Alternating Feature Map with Hybrid Entanglement.
    
    This feature map encodes an 80-dimensional PCA-transformed input by dividing it into 10 blocks, each with 8 features,
    so that every qubit has its dedicated block. For each qubit, an 8-gate rotation sequence is applied where the rotations
    alternate between R_Y and R_Z. Each rotation angle is computed as the product of a uniform scaling factor (alpha) and
    the corresponding feature value. 
    
    After local encoding, a hybrid entanglement operation U_hybrid is applied, which is composed of:
      1. A ring of nearest-neighbor CNOT gates (U_ring) that establishes local correlations between adjacent qubits.
      2. A selective tree entanglement (U_selective_tree) built based on a pre-analysis of the PCA variances. In this
         selective tree, the qubit with the highest PCA variance is designated as the central hub and is connected via
         CNOT gates to all other qubits, thereby emphasizing the global integration of the most significant features.
    
    The overall circuit is given by:
      |Φ(x)⟩ = U_hybrid ( ⊗_{j=1}^{10} ∏_{k=1}^{8} R_{θ_{j,k}}(α · x_{8(j-1)+k}) ) |0⟩^(⊗10),
    where θ_{j,k} = Y when k is odd and Z when k is even.
    
    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        alpha (float): Uniform scaling factor for the rotation angles (default is 1.0).
        pca_variances (np.ndarray): A 1D array of length n_qubits representing the PCA variances for each qubit. These
                                      values are used to determine the selective tree connectivity. If not provided, a
                                      default descending vector is used.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, pca_variances: np.ndarray = None) -> None:
        """Initialize the Standard Uniform Alternating Feature Map with Hybrid Entanglement.
        
        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha (float): Uniform scaling factor for rotation angles. Default is 1.0.
            pca_variances (np.ndarray, optional): A 1D array with length equal to n_qubits representing the PCA variances.
                If None, a default array is used (e.g., linearly spaced values from 1.0 to 0.1).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.features_per_qubit: int = 8  # Each qubit encodes 8 features from the 80-dimensional input

        if pca_variances is None:
            # Default: linearly spaced values from 1.0 (highest variance) to 0.1 (lowest variance)
            self.pca_variances = np.linspace(1.0, 0.1, self.n_qubits)
        else:
            if pca_variances.shape != (self.n_qubits,):
                raise ValueError(f"pca_variances must be of shape ({self.n_qubits},) but got {pca_variances.shape}")
            self.pca_variances = pca_variances

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Standard Uniform Alternating Feature Map with Hybrid Entanglement.
        
        The circuit is built in two stages:
          1. Local encoding: The 80-dimensional input is partitioned into 10 blocks of 8 features. For each qubit,
             an 8-step sequence of rotations is applied. The rotation type alternates:
                - For odd-indexed rotations (k mod 2 = 1): R_Y with angle = alpha * corresponding feature.
                - For even-indexed rotations (k mod 2 = 0): R_Z with angle = alpha * corresponding feature.
          2. Hybrid entanglement: 
             - First, U_ring is applied by implementing a ring of nearest-neighbor CNOT gates.
             - Second, U_selective_tree is applied by connecting the qubit with the highest PCA variance (hub) to
               all other qubits via CNOT gates.
        
        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")
        
        # Stage 1: Local encoding
        for j in range(self.n_qubits):
            block_start = j * self.features_per_qubit
            for k in range(self.features_per_qubit):
                angle = self.alpha * x[block_start + k]
                # Rotation type: R_Y if (k+1) is odd, R_Z if (k+1) is even (1-indexed)
                if (k + 1) % 2 == 1:
                    qml.RY(phi=angle, wires=[j])
                else:
                    qml.RZ(phi=angle, wires=[j])
        
        # Stage 2: Hybrid Entanglement
        # Part A: Ring entanglement (nearest-neighbor CNOTs in a ring topology)
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CNOT(wires=[j, next_qubit])
        
        # Part B: Selective tree entanglement based on PCA variances
        # Determine the hub as the qubit with the highest PCA variance
        hub = int(np.argmax(self.pca_variances))
        # Connect the hub to every other qubit
        for i in range(self.n_qubits):
            if i != hub:
                qml.CNOT(wires=[hub, i])
