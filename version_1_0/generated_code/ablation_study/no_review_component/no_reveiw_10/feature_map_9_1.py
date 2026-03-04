import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if necessary


class IterativeResidualGlobalBoosterMapV1(BaseFeatureMap):
    """
    Iterative Residual Global Booster Map v1

    This feature map encodes an 80-dimensional PCA-reduced input vector into a quantum state on a 10-qubit system by partitioning the input into 8 layers (each with 10 features).
    For each layer, the following operations are applied in sequence:
      1. Pre-skip Stage: For each qubit, apply RX(delta * x) to directly encode the raw features.
      2. First Mini Rotation Block: For each qubit, apply RX(alpha * x) followed by RZ(beta * x) for preliminary data processing.
      3. Local Entanglement: Apply a ring of CZ gates connecting each qubit with its adjacent neighbor (with wrap-around) to capture short-range correlations.
      4. Mid-skip Stage: For each qubit, apply RX(kappa * x) to reintroduce the original data and prevent degradation.
      5. Second Mini Rotation Block: For each qubit, apply RY(theta * x) followed by a PhaseShift (acting as Rϕ) with angle (lam * x) to further transform the state.
      6. Global Entanglement: Apply all-to-all CZ gates between every pair of qubits to integrate long-range interactions.
      7. Terminal Skip Stage: For each qubit, apply RX(mu * x) to reinforce the original input.

    The rotation angles are computed as fixed, linear functions of the normalized input features, ensuring non-trainability of the encoding.
    
    Expected input dimension: reps * n_qubits (default 8 * 10 = 80).
    """

    def __init__(self, n_qubits: int, delta: float = 0.5, alpha: float = 0.5, beta: float = 0.5,
                 kappa: float = 0.5, theta: float = 0.5, lam: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Iterative Residual Global Booster Map v1.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            delta (float, optional): Scaling factor for the pre-skip RX rotation. Default is 0.5.
            alpha (float, optional): Scaling factor for the RX rotation in the first mini rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ rotation in the first mini rotation block. Default is 0.5.
            kappa (float, optional): Scaling factor for the mid-skip RX rotation. Default is 0.5.
            theta (float, optional): Scaling factor for the RY rotation in the second mini rotation block. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift (Rϕ) in the second mini rotation block. Default is 0.5.
            mu (float, optional): Scaling factor for the terminal RX skip rotation. Default is 0.5.
            reps (int, optional): Number of layers. Expected input dimension is reps * n_qubits (default 8 * 10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta
        self.alpha: float = alpha
        self.beta: float = beta
        self.kappa: float = kappa
        self.theta: float = theta
        self.lam: float = lam
        self.mu: float = mu
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Iterative Residual Global Booster Map v1.

        The 80-dimensional input vector is divided into layers, each processing n_qubits features. For each layer, the following sequence is executed:
          1. Pre-skip Stage: RX(delta * x) on each qubit for direct feature encoding.
          2. First Mini Rotation Block: RX(alpha * x) then RZ(beta * x) on each qubit for preliminary processing.
          3. Local Entanglement: A ring of CZ gates connecting adjacent qubits to capture short-range correlations.
          4. Mid-skip Stage: RX(kappa * x) on each qubit to reintroduce and preserve the original data.
          5. Second Mini Rotation Block: RY(theta * x) and PhaseShift(lam * x) on each qubit for further transformation.
          6. Global Entanglement: All-to-all CZ gates to integrate long-range interactions between qubits.
          7. Terminal Skip Stage: RX(mu * x) on each qubit to reinforce the initial features.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each feature must be normalized to the range [0.0, 1.0].
        """
        # Verify that the input dimension matches the expected dimension
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        # Process each layer
        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Pre-skip Stage: Direct encoding with RX rotations
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. First Mini Rotation Block: Apply RX then RZ rotations
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])

            # 3. Local Entanglement: Ring of CZ gates connecting each qubit with its adjacent neighbor
            for qubit in range(self.n_qubits):
                partner = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, partner])

            # 4. Mid-skip Stage: Reintroduce original data with RX rotation
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.kappa * feature_value, wires=[qubit])

            # 5. Second Mini Rotation Block: Apply RY then PhaseShift (as Rϕ) rotations
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])

            # 6. Global Entanglement: All-to-all CZ gates for long-range interactions
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 7. Terminal Skip Stage: Reinforce original input with RX rotation
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.mu * feature_value, wires=[qubit])
