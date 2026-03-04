import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DenseGlobalEntanglementReUploadingMap(BaseFeatureMap):
    """Dense Global Entanglement Re-uploading Map feature map.

    This feature map divides the 80 PCA-reduced features into 8 sequential layers on a 10-qubit device.
    In each layer, every qubit is encoded by applying an RY gate followed by an RX gate. The rotation angles
    are computed as linear functions of the corresponding input feature, scaled by non-trainable PCA variance
    factors to accentuate high-variance information.

    After the rotation step, a fixed, data-aware cyclic permutation operator is applied to deterministically
    rotate the feature-to-qubit mapping. This is followed by a local entanglement block implemented as a ring of
    CNOT gates to capture adjacent, local correlations. Finally, a global entanglement block consisting of
    all-to-all CZ gates is applied to reinforce robust non-local interactions across the qubit array.

    Overall, the circuit is constructed as:

      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_global · U_ring · U_perm^(d)(l) · ⨂₍ⱼ₌₀₎⁹ ( R_y(γ · λ_{f(l,j)} · x_{f(l,j)})  R_x(β · λ_{f(l,j)} · x_{f(l,j)}) ) ] |0⟩^(⊗10),

    where the feature mapping is defined by

      f(l, j) = l * n_qubits + ((j + l) mod n_qubits),

    U_global = ∏₍ᵢ<ₖ₎ CZ_{i,k} (all-to-all CZ connectivity), U_ring is the nearest-neighbor CNOT ring, and
    U_perm^(d)(l) is a fixed data-aware cyclic permutation operator implemented with SWAP gates.

    Hyperparameters:
      n_qubits : int        - Number of qubits (default: 10).
      layers   : int        - Number of layers (default: 8, yielding 80 features).
      gamma    : float      - Scaling factor for RY rotations (default: 1.0).
      beta     : float      - Scaling factor for RX rotations (default: 1.0).
      variance : np.ndarray - PCA variance factors for each feature (expected shape (80,)).
                         If None, a vector of ones is used.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Dense Global Entanglement Re-uploading Map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (total features = 80).
            gamma (float): Scaling factor for RY rotations. Default is 1.0.
            beta (float): Scaling factor for RX rotations. Default is 1.0.
            variance (np.ndarray): PCA variance factors (shape (80,)). If None, uses a vector of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.gamma: float = gamma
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
        """Construct the Dense Global Entanglement Re-uploading Map quantum circuit.
        
        For each layer l (from 0 to layers-1):
          1. Data Encoding: For each qubit j (0 to n_qubits-1), compute the feature index using the fixed cyclic
             permutation mapping:
                   f(l, j) = l * n_qubits + ((j + l) mod n_qubits)
             Then, apply an RY rotation followed by an RX rotation with angles:
                   angle_RY = gamma * variance[f(l, j)] * x[f(l, j)]
                   angle_RX = beta * variance[f(l, j)] * x[f(l, j)]
          2. Permutation: Apply a fixed data-aware cyclic permutation operator using SWAP gates.
          3. Local Entanglement: Apply a ring of CNOT gates connecting each qubit to its neighbor.
          4. Global Entanglement: Apply an all-to-all CZ gate network to entangle all qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80
        
        for l in range(self.layers):
            # Step 1: Data encoding via rotations
            for j in range(self.n_qubits):
                # Compute permuted feature index: f(l, j) = l*n_qubits + ((j + l) mod n_qubits)
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index = feature_index % num_features
                
                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RY(phi=angle_ry, wires=[j])
                qml.RX(phi=angle_rx, wires=[j])
            
            # Step 2: Apply the fixed, data-aware cyclic permutation operator using SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
            
            # Step 3: Local entanglement block - ring of CNOT gates
            for i in range(self.n_qubits):
                next_i = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_i])
            
            # Step 4: Global entanglement block - all-to-all CZ connectivity
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
