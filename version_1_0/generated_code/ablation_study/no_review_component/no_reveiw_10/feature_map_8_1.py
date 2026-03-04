import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class DeepResidualInterleavedGlobalMapV4(BaseFeatureMap):
    """
    Deep Residual Interleaved Global Map v4

    This feature map encodes an 80-dimensional input vector into a quantum state on a 10-qubit device
    by cyclically segmenting the input into 8 layers (with 10 features per layer). For each layer, the following
    operations are applied in sequence on the 10 qubits:
      1. Pre-skip Stage: Apply an RX rotation with angle δ · x to directly inject the raw feature data.
      2. Extended Rotation Block: For each qubit, apply RX (angle α · x), followed by RZ (angle β · x),
         then RY (angle θ · x) and a PhaseShift (acting as Rφ with angle λ · x) to encode additional data.
      3. Local Entanglement (U_local): A ring of CZ gates connecting each qubit to its adjacent neighbor.
      4. Global Entanglement (U_global): An all-to-all CZ entanglement connecting every pair of qubits to capture
         global correlations.
      5. Second Local Entanglement (U_local2): A reverse-order local entanglement where each qubit is entangled with
         its preceding qubit (with wrap-around), reinforcing neighboring correlations.
      6. Terminal Skip Stage: A final RX rotation with angle μ · x is applied to reintroduce the original signal,
         serving as a residual connection.

    All rotation angles are computed as fixed linear functions of the input features, ensuring non-trainable,
    linear encoding. The modular design makes this circuit suitable for parallelized implementations on
    hybrid CPU–FPGA systems and robust against noise on quantum hardware.
    
    Expected input dimension: reps * n_qubits (default 8 * 10 = 80).
    """

    def __init__(self, n_qubits: int, delta: float = 0.5, alpha: float = 0.5, beta: float = 0.5,
                 theta: float = 0.5, lam: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Deep Residual Interleaved Global Map v4.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            delta (float, optional): Scaling factor for the pre-skip RX rotation. Default is 0.5.
            alpha (float, optional): Scaling factor for the RX gate in the extended rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ gate in the extended rotation block. Default is 0.5.
            theta (float, optional): Scaling factor for the RY gate in the extended rotation block. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift (Rφ) gate in the extended rotation block. Default is 0.5.
            mu (float, optional): Scaling factor for the terminal RX skip rotation. Default is 0.5.
            reps (int, optional): Number of layers. Expected input dimension is reps * n_qubits (default 8 * 10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta
        self.alpha: float = alpha
        self.beta: float = beta
        self.theta: float = theta
        self.lam: float = lam
        self.mu: float = mu
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Deep Residual Interleaved Global Map v4.

        The 80-dimensional input vector is segmented into layers, with each layer processing n_qubits (10) features.
        For each layer l, the following operations are applied in order:
          1. Pre-skip Stage: For each qubit, apply RX with angle δ multiplied by the corresponding feature value.
          2. Extended Rotation Block: For each qubit, apply RX (α · x), RZ (β · x), RY (θ · x), and PhaseShift (λ · x).
          3. U_local: Apply a CZ gate between each qubit and its adjacent neighbor (ring structure).
          4. U_global: Apply CZ gates between every pair of qubits (all-to-all entanglement).
          5. U_local2: Apply a CZ gate between each qubit and its preceding qubit (reverse ring structure).
          6. Terminal Skip Stage: For each qubit, apply RX with angle μ multiplied by the corresponding feature value.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each element should be normalized to the range [0.0, 1.0].
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Pre-skip Stage: Inject raw feature information with RX(delta * x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. Extended Rotation Block: Apply RX(alpha*x), RZ(beta*x), RY(theta*x), and PhaseShift(lambda*x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])

            # 3. U_local: Local entanglement - ring of CZ gates between adjacent qubits
            for qubit in range(self.n_qubits):
                partner = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, partner])

            # 4. U_global: Global entanglement - apply CZ between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 5. U_local2: Second local entanglement - reverse ring connecting each qubit with its preceding neighbor
            for qubit in range(self.n_qubits):
                partner = (qubit - 1) % self.n_qubits
                qml.CZ(wires=[partner, qubit])

            # 6. Terminal Skip Stage: Reinforce the original signal with RX(mu * x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.mu * feature_value, wires=[qubit])
