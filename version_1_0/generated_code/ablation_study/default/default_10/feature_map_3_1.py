import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicVarianceAwareGlobalReUploadingMap(BaseFeatureMap):
    """Dynamic Variance-Aware Global Re-uploading Map feature map.

    This feature map partitions the 80 input features into 8 layers and distributes them on a 10-qubit system.
    In each layer, every qubit is rotated using an RY gate and an RX gate with rotation angles computed as
    linear functions of the PCA-reduced input features, each scaled by fixed, non-trainable PCA variance
    factors (thereby emphasizing high-variance components). A subsequent local entanglement block, implemented
    as a ring of CNOT gates, captures adjacent correlations between qubits. Then, a dynamic global entanglement
    block is conditionally activated using an all-to-all CZ gate network if a precomputed inter-feature correlation
    metric M(l) exceeds a dynamically calibrated threshold θ (computed as threshold_base + tau_noise).
    Finally, a cyclic permutation operator (implemented via SWAP gates) is applied to rotate feature assignments
    among the qubits, mitigating localized representation bias while preserving the strictly linear, non-trainable
    encoding.

    The overall circuit is given by:

       |Φ(x)⟩ = ∏ₗ₌₁⁸ [ (δ(l) U_global + (1-δ(l)) I) · U_ring · U_perm^(l) · ⊗₍ⱼ₌₁₎¹⁰ (R_y(γ·λ₍f(l,j)₎·x₍f(l,j)₎) R_x(β·λ₍f(l,j)₎·x₍f(l,j)₎)) ] |0⟩^(⊗10),

    where δ(l) = 1 if M(l) > θ and 0 otherwise, with θ = threshold_base + tau_noise, and f(l,j) = l*n_qubits + j (cycling through if necessary).

    Hyperparameters:
      n_qubits: int
          Number of qubits (default is 10).
      layers: int
          Number of layers (default is 8, yielding 80 feature encodings).
      gamma: float
          Scaling factor for the RY rotations (default is 1.0).
      beta: float
          Scaling factor for the RX rotations (default is 1.0).
      variance: np.ndarray or None
          Non-trainable PCA variance factors for each feature (expected shape (80,)); if None, a vector of ones is used.
      metrics: np.ndarray or None
          Precomputed inter-feature correlation metrics for each layer (expected shape (layers,)); if None, a vector of ones is used.
      threshold_base: float
          Base threshold for global entanglement activation (default is 0.5).
      tau_noise: float
          Noise-buffer term added to the threshold (default is 0.0).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, beta: float = 1.0,
                 variance: np.ndarray = None, metrics: np.ndarray = None,
                 threshold_base: float = 0.5, tau_noise: float = 0.0) -> None:
        """Initialize the Dynamic Variance-Aware Global Re-uploading Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            gamma (float, optional): Scaling factor for RY rotations. Default is 1.0.
            beta (float, optional): Scaling factor for RX rotations. Default is 1.0.
            variance (np.ndarray, optional): PCA variance factors for each feature (80,). If None, a vector of ones is used.
            metrics (np.ndarray, optional): Precomputed correlation metrics for each layer (shape = (layers,)). If None, a vector of ones is used.
            threshold_base (float, optional): Base threshold for global entanglement activation. Default is 0.5.
            tau_noise (float, optional): Noise-buffer term added to the threshold. Default is 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.gamma: float = gamma
        self.beta: float = beta

        # Set PCA variance factors; expect 80 elements
        if variance is None:
            self.variance = np.ones(80)
        else:
            self.variance = variance
        if len(self.variance) != 80:
            raise ValueError("Variance array must have 80 elements.")

        # Set precomputed inter-feature correlation metrics for each layer; expect 'layers' elements
        if metrics is None:
            self.metrics = np.ones(layers)
        else:
            self.metrics = metrics
        if len(self.metrics) != layers:
            raise ValueError("Metrics array must have the same number of elements as layers.")

        # Set the dynamic threshold: θ = threshold_base + tau_noise
        self.threshold: float = threshold_base + tau_noise

        total_features = self.n_qubits * self.layers
        if total_features != 80:
            print(f"Warning: n_qubits * layers = {total_features} != 80. The input vector will be cycled accordingly.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Dynamic Variance-Aware Global Re-uploading Map quantum circuit.

        For each layer, the following operations are applied in sequence:
          1. Data encoding: For each qubit, apply RY and RX rotations with angles computed as:
             angle_RY = gamma * variance * x and angle_RX = beta * variance * x, using the feature indexed by f(l, j).
          2. Cyclic permutation: Apply a cyclic permutation operator (via SWAP gates) to rotate the qubit ordering.
          3. Local entanglement: Apply a ring of CNOT gates connecting nearest-neighbor qubits.
          4. Dynamic global entanglement: If the precomputed metric for the current layer exceeds the threshold
             (i.e., if self.metrics[l] > self.threshold), apply an all-to-all CZ gate network; otherwise, do nothing.

        Args:
            x (np.ndarray): An input feature vector of shape (80,), with values normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Step 1: Data encoding using single-qubit rotations
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + j
                if feature_index >= num_features:
                    feature_index = feature_index % num_features  # Cycle through features if necessary

                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]

                qml.RY(phi=angle_ry, wires=[j])
                qml.RX(phi=angle_rx, wires=[j])

            # Step 2: Apply cyclic permutation operator via SWAP gates to rotate qubit assignments
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])

            # Step 3: Local entanglement block: ring of CNOT gates connecting adjacent qubits
            for j in range(self.n_qubits):
                next_q = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_q])

            # Step 4: Dynamic global entanglement block using all-to-all CZ connectivity
            # Activate if the precomputed metric for this layer exceeds the threshold
            if self.metrics[l] > self.threshold:
                for i in range(self.n_qubits - 1):
                    for k in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, k])
