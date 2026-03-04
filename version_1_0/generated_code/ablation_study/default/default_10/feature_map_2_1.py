import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveGlobalReUploadingMap(BaseFeatureMap):
    """Adaptive Global Re-uploading Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced input vector into groups based on PCA
    explained variance ratios, allowing higher-variance features to be emphasized. For each layer, every
    qubit undergoes two rotation gates, RY and RX, with angles computed as linear functions of the
    corresponding feature value scaled by non-trainable PCA variance factors. A local entanglement block
    (a ring of CNOT gates) is then applied to capture nearest-neighbor correlations. Additionally, a
    global entanglement block using all-to-all CZ connectivity is introduced every two layers (when
    (layer+1) is even), thereby mixing information globally. Fixed scaling factors gamma and beta
    adjust the rotation angles, and can be optimized offline for noise robustness in QSVM applications.

    The overall circuit is given by:

        |Φ(x)⟩ = ∏_(l=1)^8 [ U_global^(l) · ( U_ring · ⊗_(j=1)^n_qubits ( R_y(γ λ_{f(l,j)} x_{f(l,j)}) R_x(β λ_{f(l,j)} x_{f(l,j)}) ) ) ] |0⟩^(⊗n_qubits)

    where U_global^(l) = ∏_(i<k) CZ_{i,k} if l is even (i.e., every two layers) and the mapping f(l, j)
    is defined as f(l, j) = l * n_qubits + j (cycling through the input vector if needed).

    Hyperparameters:
      n_qubits: int
          Number of qubits; default is 10.
      layers: int
          Number of layers; default is 8 (which with 10 qubits yields 80 feature encodings).
      gamma: float
          Scaling factor for the RY rotations; default is 1.0.
      beta: float
          Scaling factor for the RX rotations; default is 1.0.
      variance: np.ndarray or None
          Non-trainable PCA variance factors of shape (80,). If None, a vector of ones is used.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Adaptive Global Re-uploading Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            gamma (float, optional): Scaling factor for RY rotations. Default is 1.0.
            beta (float, optional): Scaling factor for RX rotations. Default is 1.0.
            variance (np.ndarray, optional): PCA variance factors of shape (80,). If None, defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.gamma: float = gamma
        self.beta: float = beta

        # If no PCA variance factors provided, use a vector of ones (no scaling differential).
        if variance is None:
            self.variance = np.ones(80)
        else:
            self.variance = variance

        total_features = self.n_qubits * self.layers
        if total_features != 80:
            print(f"Warning: n_qubits * layers = {total_features} != 80. The input vector will be cycled through accordingly.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Adaptive Global Re-uploading Map quantum circuit.

        For each layer, the circuit encodes 10 features via RY and RX rotations using angles scaled by PCA
        variance factors and fixed scaling factors gamma and beta. A local entanglement block (ring of CNOT
        gates) is then applied. Every two layers (i.e. when (layer+1) is even), a global entanglement block
        with all-to-all CZ connectivity is added to enhance inter-qubit correlations.

        Args:
            x (np.ndarray): An input array of shape (80,), with values normalized in [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for layer in range(self.layers):
            # Apply adaptive rotation gates for each qubit in this layer
            for qubit in range(self.n_qubits):
                # Map layer and qubit index to the corresponding feature index
                feature_index = layer * self.n_qubits + qubit
                if feature_index >= num_features:
                    feature_index = feature_index % num_features  # Cycle through if necessary

                # Compute rotation angles scaled by PCA variance factors
                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]

                # Apply the rotation gates: first RY then RX
                qml.RY(phi=angle_ry, wires=[qubit])
                qml.RX(phi=angle_rx, wires=[qubit])

            # Apply local entanglement block: a ring of CNOT gates connecting nearest neighbors
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # Every two layers (i.e., when (layer+1) is even), apply a global entanglement block with all-to-all CZ gates
            if (layer + 1) % 2 == 0:
                for i in range(self.n_qubits - 1):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
