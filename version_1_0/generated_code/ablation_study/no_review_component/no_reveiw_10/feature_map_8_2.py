import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class BalancedHybridLocalGlobalFusionMapV4(BaseFeatureMap):
    """
    Balanced Hybrid Local-Global Fusion Map v4

    This quantum feature map encodes an 80-dimensional PCA-reduced input vector into a quantum state on a 10-qubit device.
    The input vector is partitioned into 8 layers (with 10 features per layer). For each layer, the following operations are applied:
      1. Pre-skip Stage: For each qubit, apply an RX rotation with angle δ · x to re-upload raw feature data.
      2. First Mini Rotation Block: For each qubit, apply an RX rotation (angle α · x) followed by an RZ rotation (angle β · x) for initial linear encoding.
      3. Local Entanglement (U_local): Apply a ring of CZ gates connecting each qubit to its adjacent neighbor to capture short-range correlations.
      4. Second Mini Rotation Block: For each qubit, apply an RY rotation (angle θ · x) and a PhaseShift (acting as Rφ, with angle λ · x) to further refine features.
      5. Global Entanglement (U_global): Apply all-to-all CZ gates to capture long-range correlations across qubits.
      6. Terminal Skip Stage: For each qubit, apply an RX rotation (angle μ · x) to reinforce the original input.

    The scaling parameters (δ, α, β, θ, λ, μ) are fixed non-trainable constants. The modular and balanced design
    interleaves local and global operations for effective multi-scale feature fusion, targeting improved QSVM classification
    performance on quantum hardware.

    Expected input dimension: reps * n_qubits (default 8 * 10 = 80).
    """

    def __init__(self, n_qubits: int, delta: float = 0.5, alpha: float = 0.5, beta: float = 0.5,
                 theta: float = 0.5, lam: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Balanced Hybrid Local-Global Fusion Map v4.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            delta (float, optional): Scaling factor for the pre-skip RX rotation. Default is 0.5.
            alpha (float, optional): Scaling factor for the RX gate in the first mini rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ gate in the first mini rotation block. Default is 0.5.
            theta (float, optional): Scaling factor for the RY gate in the second mini rotation block. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift (Rφ) gate in the second mini rotation block. Default is 0.5.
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
        Create the quantum circuit for the Balanced Hybrid Local-Global Fusion Map v4.

        The 80-dimensional input vector is segmented into layers, with each layer processing n_qubits features.
        For each layer l, the operations are applied sequentially as follows:
          1. Pre-skip Stage: Apply RX(delta * x) to each qubit to re-upload raw data.
          2. First Mini Rotation Block: Apply RX(alpha * x) followed by RZ(beta * x) to each qubit.
          3. Local Entanglement (U_local): Apply a CZ gate between each qubit and its adjacent neighbor (ring structure).
          4. Second Mini Rotation Block: Apply RY(theta * x) followed by PhaseShift(lam * x) to each qubit.
          5. Global Entanglement (U_global): Apply CZ gates between every pair of qubits (all-to-all connectivity).
          6. Terminal Skip Stage: Apply RX(mu * x) to each qubit to reinforce the original input.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each feature should be normalized to the range [0.0, 1.0].
        """
        # Verify the input dimension
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Pre-skip Stage: Re-upload raw data using RX rotations
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. First Mini Rotation Block: RX then RZ for initial linear encoding
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])

            # 3. Local Entanglement (U_local): Ring of CZ gates connecting adjacent qubits
            for qubit in range(self.n_qubits):
                partner = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, partner])

            # 4. Second Mini Rotation Block: RY then PhaseShift for refined encoding
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])

            # 5. Global Entanglement (U_global): All-to-all CZ gates for long-range correlations
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 6. Terminal Skip Stage: Reinforce the original input with an RX rotation
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.mu * feature_value, wires=[qubit])
