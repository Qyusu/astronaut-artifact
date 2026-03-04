import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Local Block Rotation with Multi-Layered Entanglement feature map.
    
    This feature map partitions an 80-dimensional input vector (obtained via PCA) into 10 non-overlapping groups of 8 features,
    with each group assigned to a dedicated qubit. For each qubit, a predefined sequence of rotation gates is applied.
    Specifically, for every qubit q, the corresponding 8 features are processed in sequence:
      - For each feature j (j = 1,...,8), the rotation angles are computed as:
            angle_z = alpha[q, j] * x[8*q + j]
            angle_y = beta[q, j] * x[8*q + j]
        and the rotations RZ and RY are applied in that order.
    
    After the local rotations on all qubits, two entanglement layers are applied:
      1. A cyclic ring entanglement (E_ring) using CNOT gates between each qubit and its neighbor (q -> q+1 mod n_qubits).
      2. A next-nearest neighbour entanglement (E_NN) using CNOT gates between each qubit and the qubit two positions ahead (q -> q+2 mod n_qubits).
    
    These operations can be repeated for L layers (n_layers) to enhance the expressivity of the kernel.
    
    The overall circuit is given by:
        |Φ(x)> = (∏_{l=1}^{L} [ E_NN  E_ring  ⊗_{q=1}^{10} ∏_{j=1}^{8} (RZ(α_{q,j} * x_{8*q+j}) RY(β_{q,j} * x_{8*q+j}) ) ]) |0>^{⊗10}
    
    Note: The scaling factors α_{q,j} and β_{q,j} are fixed, non-trainable parameters determined from offline statistical analysis.
    """
    def __init__(self, n_qubits: int = 10, n_layers: int = 1, 
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Enhanced Local Block Rotation with Multi-Layered Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input, 10 is expected. Default is 10.
            n_layers (int, optional): Number of layers (repetitions) of the local rotations and entanglement blocks. Default is 1.
            alpha (np.ndarray, optional): A fixed scaling factor matrix for RZ rotations with shape (n_qubits, 8).
                                          If None, a default matrix with all entries set to π is used.
            beta (np.ndarray, optional): A fixed scaling factor matrix for RY rotations with shape (n_qubits, 8).
                                         If None, a default matrix with all entries set to π is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        
        # Initialize scaling factor matrices for rotations if not provided
        if alpha is None:
            self.alpha: np.ndarray = np.pi * np.ones((n_qubits, 8))
        else:
            if alpha.shape != (n_qubits, 8):
                raise ValueError(f"alpha must have shape (n_qubits, 8). Got {alpha.shape} instead.")
            self.alpha = alpha

        if beta is None:
            self.beta: np.ndarray = np.pi * np.ones((n_qubits, 8))
        else:
            if beta.shape != (n_qubits, 8):
                raise ValueError(f"beta must have shape (n_qubits, 8). Got {beta.shape} instead.")
            self.beta = beta
    
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map using enhanced local block rotations and multi-layered entanglement.
        
        The input vector x is expected to have 80 elements. It is partitioned into 10 groups of 8 features each. For each qubit,
        the following steps are performed in every layer:
          1. For j from 0 to 7, apply the rotation gates:
                - RZ with angle = alpha[q, j] * x[8*q + j]
                - RY with angle = beta[q, j] * x[8*q + j]
          2. Apply a cyclic ring entanglement layer using CNOT gates between qubit q and qubit (q+1 mod n_qubits).
          3. Apply a next-nearest neighbor entanglement layer using CNOT gates between qubit q and qubit (q+2 mod n_qubits).
        These layers are repeated n_layers times.
        
        Args:
            x (np.ndarray): Input data vector with 80 elements.
        """
        expected_length: int = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector must have {expected_length} features, but got {x.shape[0]}.")
        
        # Layer repetition
        for layer in range(self.n_layers):
            # Apply local rotation blocks for each qubit
            for q in range(self.n_qubits):
                base_idx: int = 8 * q
                for j in range(8):
                    feature_value: float = x[base_idx + j]
                    angle_z: float = self.alpha[q, j] * feature_value
                    angle_y: float = self.beta[q, j] * feature_value
                    # Apply RZ followed by RY for this feature
                    qml.RZ(phi=angle_z, wires=[q])
                    qml.RY(phi=angle_y, wires=[q])
            
            # Apply cyclic ring entanglement (E_ring): each qubit q with qubit (q+1 mod n_qubits)
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Apply next-nearest neighbor entanglement (E_NN): each qubit q with qubit (q+2 mod n_qubits)
            for q in range(self.n_qubits):
                target: int = (q + 2) % self.n_qubits
                qml.CNOT(wires=[q, target])
