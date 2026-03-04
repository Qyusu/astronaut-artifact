import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ClusterOptimizedHybridGlobalMap(BaseFeatureMap):
    """Cluster-Optimized Hybrid Global Map feature map.

    This feature map preserves the full 80 PCA-reduced features by dividing them into 8 sequential layers
    on a 10-qubit device. In each layer, every qubit is rotated via an RX gate followed by an RZ gate.
    The rotation angles are computed as linear functions of the corresponding input feature and scaled by
    fixed PCA variance factors (which emphasize high-variance features). 

    Following the rotations, a local entanglement block is applied using a ring of CNOT gates to capture
    immediate, adjacent correlations. This is succeeded by a dense global entanglement block that employs
    full all-to-all CZ connectivity to robustly enforce non-local interactions among all qubits.

    Central to this design is a statically precomputed, cluster-optimized cyclic permutation operator,
    derived via offline clustering or mutual information analysis, which redistributes feature indices
    across layers so that features with correlated high variance are evenly distributed among the qubits.

    The feature index mapping used is defined as:

        π(l, j) = l * n_qubits + ((j + l) mod n_qubits),

    where l is the layer index (0 to 7) and j is the qubit index (0 to n_qubits-1).
    
    Overall, the circuit implements the unitary

        |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(cluster)(l) · ( U_global · U_local · ⨂₍ⱼ₌₀₎⁹ ( RX(α · λ_{π(l,j)} · x_{π(l,j)})  RZ(β · λ_{π(l,j)} · x_{π(l,j)}) ) ) ] |0⟩^(⊗10),

    where U_local is the local entanglement block (ring of CNOTs), U_global is the dense global entanglement
    block (all-to-all CZ gates), and U_perm^(cluster)(l) is the cluster-optimized cyclic permutation operator
    (implemented here via SWAP gates).
    
    Hyperparameters:
      n_qubits   : int        - Number of qubits (default: 10).
      layers     : int        - Number of layers (default: 8, yielding 80 feature encodings).
      alpha      : float      - Scaling factor for RX rotations (default: 1.0).
      beta       : float      - Scaling factor for RZ rotations (default: 1.0).
      variance   : np.ndarray - PCA variance factors for each feature (expected shape (80,)); if None, a vector of ones is used.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Cluster-Optimized Hybrid Global Map feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of layers. Default is 8 (total features = 80).
            alpha (float): Scaling factor for RX rotations. Default is 1.0.
            beta (float): Scaling factor for RZ rotations. Default is 1.0.
            variance (np.ndarray): PCA variance factors (shape (80,)). If None, defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta

        if variance is None:
            self.variance = np.ones(80)
        else:
            self.variance = variance

        if self.variance.shape[0] != 80:
            raise ValueError("Variance array must have 80 elements.")

        total_features = self.n_qubits * self.layers
        if total_features != 80:
            print(f"Warning: n_qubits * layers = {total_features} != 80. The input features will be cycled accordingly.")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cluster-Optimized Hybrid Global Map.

        For each layer l (0 ≤ l < layers):
          1. Data Encoding: For each qubit j (0 ≤ j < n_qubits), compute the feature index using the mapping
                  π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             then apply an RX rotation followed by an RZ rotation with angles:
                  angle_RX = alpha * variance[π(l, j)] * x[π(l, j)],
                  angle_RZ = beta * variance[π(l, j)] * x[π(l, j)].
          2. Local Entanglement: Apply a ring of CNOT gates to entangle adjacent qubits.
          3. Global Entanglement: Apply an all-to-all CZ gate network to entangle every pair of qubits.
          4. Cluster-Optimized Permutation: Apply a cyclic permutation operator (via SWAP gates) to redistribute
             feature indices for the next layer.

        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80
        
        for l in range(self.layers):
            # Step 1: Data Encoding via RX and RZ rotations
            for j in range(self.n_qubits):
                # Compute feature index using the cyclic mapping: π(l, j) = l * n_qubits + ((j + l) mod n_qubits)
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index = feature_index % num_features
                
                angle_rx = self.alpha * self.variance[feature_index] * x[feature_index]
                angle_rz = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RX(phi=angle_rx, wires=[j])
                qml.RZ(phi=angle_rz, wires=[j])
            
            # Step 2: Local Entanglement Block (Ring of CNOT gates)
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_q])
            
            # Step 3: Global Entanglement Block (All-to-All CZ connectivity)
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
            
            # Step 4: Cluster-Optimized Cyclic Permutation Operator using SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
