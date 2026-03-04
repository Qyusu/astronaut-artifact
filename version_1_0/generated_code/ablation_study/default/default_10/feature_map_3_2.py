import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SystematicCyclicHighVariancePermutationMap(BaseFeatureMap):
    """Systematic Cyclic High-Variance Permutation Map feature map.

    This feature map partitions the 80-dimensional input vector into 8 layers for a 10-qubit device.
    In each layer, every qubit is rotated by RX and RZ gates where the rotation angles are computed as a linear
    function of the corresponding feature value scaled by a non-trainable PCA variance factor. In other words,
    the rotation angles are given by:

          angle_RX = α · λ · x   and   angle_RZ = β · λ · x,

    where λ is the PCA variance factor for the feature and α, β are fixed scaling parameters.
    
    The features are assigned cyclically according to a permutation mapping π(l, j) defined as:
          π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
    so that high-variance features are systematically rotated across qubits as layers progress.
    
    After the rotation stage, a local entanglement block, U_local, composed of a ring of nearest-neighbor CZ gates
    is applied to promote immediate inter-qubit mixing. Furthermore, a refined cyclic permutation operator
    U_perm is applied via a series of SWAP gates to deterministically rotate the qubit ordering across layers.
    Finally, a global entanglement operator U_global, consisting of all-to-all CZ gates, is conditionally
    introduced at a designated layer (global_layer) determined by adaptive separability thresholds, thereby
    enhancing non-local feature mixing.
    
    Overall, the circuit is described by:

        |Φ(x)⟩ = [∏ₗ₌₀⁷ ( U_perm^(SCHVP)(l) · ( ⊗₍ⱼ₌₀₎⁹ ( RX(α · λ₍π(l,j)₎ · x₍π(l,j)₎) RZ(β · λ₍π(l,j)₎ · x₍π(l,j)₎) ) ) · U_local^(l) )] |0⟩^(⊗10),

    with U_local^(l) = ∏ⱼ CZ(wires=[j, (j+1) mod n_qubits]) and
         U_global = ∏₍ᵢ<ₖ₎ CZ(wires=[i, k]) applied at the specified global_layer.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0,
                 variance: np.ndarray = None, global_layer: int = 3) -> None:
        """Initialize the Systematic Cyclic High-Variance Permutation Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers to apply. Default is 8 (10 qubits × 8 layers = 80 features).
            alpha (float): Scaling factor for RX rotations. Default is 1.0.
            beta (float): Scaling factor for RZ rotations. Default is 1.0.
            variance (np.ndarray): Non-trainable PCA variance factors for each feature (expected shape (80,)).
                                   If None, a vector of ones is used.
            global_layer (int): The layer index at which to apply the global entanglement operator.
                                Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.global_layer: int = global_layer

        # Set variance factors; if not provided, use ones
        if variance is None:
            self.variance = np.ones(80)
        else:
            self.variance = variance
        
        if self.variance.shape[0] != 80:
            raise ValueError("Variance array must have 80 elements.")
        
        total_features = n_qubits * layers
        if total_features != 80:
            print(f"Warning: n_qubits * layers = {total_features} != 80. The input vector will be cycled if necessary.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Systematic Cyclic High-Variance Permutation Map.

        For each layer l (0 ≤ l < layers):
          1. Apply a cyclic permutation operator U_perm^(SCHVP)(l) via SWAP gates to deterministically rotate
             the qubit ordering.
          2. For each qubit j, compute the permuted feature index:
                 π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             and apply RX and RZ rotations with angles:
                 angle_RX = alpha · variance[π(l,j)] · x[π(l,j)],
                 angle_RZ = beta · variance[π(l,j)] · x[π(l,j)].
          3. Apply a local entanglement block U_local^(l) using nearest-neighbor CZ gates in a ring.
          4. Conditionally, if the current layer equals global_layer, apply a global entanglement operator U_global,
             which implements full all-to-all CZ connectivity.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80
        
        for l in range(self.layers):
            # Step 1: Apply the cyclic permutation operator U_perm^(SCHVP)(l).
            # This operator cyclically shifts the qubit order using a series of SWAP gates.
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
            
            # Step 2: Data encoding via RX and RZ rotations using the cyclic permutation mapping π(l, j).
            for j in range(self.n_qubits):
                # Compute permuted feature index: π(l, j) = l * n_qubits + ((j + l) mod n_qubits)
                permuted_index = (j + l) % self.n_qubits
                feature_index = l * self.n_qubits + permuted_index
                if feature_index >= num_features:
                    feature_index = feature_index % num_features
                
                angle_rx = self.alpha * self.variance[feature_index] * x[feature_index]
                angle_rz = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RX(phi=angle_rx, wires=[j])
                qml.RZ(phi=angle_rz, wires=[j])
            
            # Step 3: Apply the local entanglement block U_local^(l): a ring of nearest-neighbor CZ gates.
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CZ(wires=[j, next_q])
            
            # Step 4: Conditionally apply the global entanglement operator U_global at the designated layer.
            if l == self.global_layer:
                for i in range(self.n_qubits - 1):
                    for k in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, k])
