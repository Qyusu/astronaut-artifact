import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingBasisReUploadingMapV3(BaseFeatureMap):
    """Alternating Basis Re-uploading Map v3 feature map.

    This feature map partitions the 80-dimensional PCA-reduced input into 8 layers for a 10-qubit device.
    In order to diversify the encoding while maintaining a strictly linear, non-trainable design, the rotation
    bases alternate between layers. For odd-numbered layers (i.e., layers 1, 3, 5, 7), each qubit is rotated
    using an RY gate (with scaling factor gamma) followed by an RX gate (with scaling factor beta).
    For even-numbered layers (i.e., layers 2, 4, 6, 8), each qubit is rotated using an RZ gate (with scaling factor alpha)
    followed by an RX gate (with scaling factor beta).

    In all cases, the rotation angles are computed as linear functions of the corresponding input feature values
    and scaled by fixed, non-trainable PCA variance factors to emphasize high-variance components. A pre-calibration
    module (conceptually) may adjust these linear mappings to account for hardware deviations.

    After the rotation block in each layer, the circuit applies a local entanglement block implemented as a ring of
    CNOT gates to capture short-range correlations, followed by a global entanglement block that applies full all-to-all
    CZ connectivity to robustly capture non-local interactions. Finally, a precomputed, cluster-optimized cyclic
    permutation operator (implemented via SWAP gates) redistributes the feature-to-qubit mapping in a moderated manner.

    The feature index mapping used is defined by:
      π(l, j) = l * n_qubits + ((j + l) mod n_qubits),
    where l is the layer index (0-indexed) and j is the qubit index.

    Overall, the unitary is given by:
      |Φ(x)⟩ = ∏ₗ₌₀⁷ [ U_perm^(cluster)(l) · ( U_global · U_ring · Rot_l ) ] |0⟩^(⊗10),
    where Rot_l is the tensor product of rotations for layer l, U_ring denotes the ring of CNOT gates, and
    U_global = ∏_{i<k} CZ_{i,k} is the dense global entanglement block.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, alpha: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Alternating Basis Re-uploading Map v3 feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers. Default is 8 (yielding 80 feature encodings).
            gamma (float): Scaling factor for RY rotations in odd-numbered layers. Default is 1.0.
            alpha (float): Scaling factor for RZ rotations in even-numbered layers. Default is 1.0.
            beta (float): Scaling factor for RX rotations in all layers. Default is 1.0.
            variance (np.ndarray): Non-trainable PCA variance factors (expected shape (80,)).
                                   If None, a vector of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta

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
        """Construct the quantum circuit for the Alternating Basis Re-uploading Map v3.

        For each layer l (0 ≤ l < layers):
          - Compute the feature index for each qubit j using the mapping:
                π(l, j) = l * n_qubits + ((j + l) mod n_qubits).
          - For layers where (l + 1) is odd (i.e. when l is even in 0-indexing):
                Apply RY(γ * λ * x) then RX(β * λ * x) on each qubit.
          - For layers where (l + 1) is even (i.e. when l is odd in 0-indexing):
                Apply RZ(α * λ * x) then RX(β * λ * x) on each qubit.
          - Apply a local entanglement block (U_ring) as a ring of CNOT gates connecting adjacent qubits.
          - Apply a global entanglement block (U_global) using all-to-all CZ gates.
          - Apply a refined cyclic permutation operator (U_perm^(cluster)) using SWAP gates to redistribute features.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized in [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80
        
        for l in range(self.layers):
            # Rotation Block
            for j in range(self.n_qubits):
                # Compute permuted feature index: π(l, j) = l*n_qubits + ((j + l) mod n_qubits)
                feature_index = l * self.n_qubits + ((j + l) % self.n_qubits)
                if feature_index >= num_features:
                    feature_index %= num_features
                
                # For odd-numbered layers (1,3,5,7) -> l even in 0-index => use RY then RX
                if l % 2 == 0:
                    angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                    angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                    qml.RY(phi=angle_ry, wires=[j])
                    qml.RX(phi=angle_rx, wires=[j])
                # For even-numbered layers (2,4,6,8) -> l odd in 0-index => use RZ then RX
                else:
                    angle_rz = self.alpha * self.variance[feature_index] * x[feature_index]
                    angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                    qml.RZ(phi=angle_rz, wires=[j])
                    qml.RX(phi=angle_rx, wires=[j])
            
            # Local Entanglement Block: Ring of CNOT gates
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_q])
            
            # Global Entanglement Block: All-to-all CZ connectivity
            for i in range(self.n_qubits - 1):
                for k in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, k])
            
            # Refined Cyclic Permutation Operator: Implemented via SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
