import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedInterleavedGlobalFusionMapV5(BaseFeatureMap):
    """
    Refined Interleaved Global Fusion Map v5

    This feature map encodes an 80-dimensional input vector onto a 10-qubit system by cyclically dividing the input into 8 layers (each with 10 features).
    For each layer, the following sequence of operations is applied:
      1. Pre-skip Stage: Apply RX (with angle delta*x) on each qubit to immediately re-upload the raw data.
      2. First Mini Rotation Block: Apply RX (with angle alpha*x) followed by RZ (with angle beta*x) to encode features.
      3. Immediate RX Skip: Apply RX (with angle kappa*x) on each qubit to reinforce the input signal.
      4. Local Entanglement Block: Implement a CZ ring by applying CZ between each qubit and its neighbor (with wrap-around) to capture short-range correlations.
      5. Second Mini Rotation Block: Apply RY (with angle theta*x) followed by a PhaseShift gate acting as R_phi (with angle lam*x) for further processing.
      6. Secondary RX Skip: Apply RX (with angle kappa2*x) to reintroduce the raw data prior to global entanglement.
      7. Global Entanglement Block: Apply all-to-all CZ gates between every pair of qubits to encode long-range interactions.
      8. Terminal RX Skip: Apply RX (with angle mu*x) on each qubit to finally reinforce the originally uploaded data.

    The rotation angles in each block are fixed, linear functions of the normalized features and are non-trainable.

    Expected input dimension: reps * n_qubits (default 8 * 10 = 80).
    """

    def __init__(self, n_qubits: int, delta: float = 0.5, alpha: float = 0.5, beta: float = 0.5,
                 kappa: float = 0.5, theta: float = 0.5, lam: float = 0.5, kappa2: float = 0.5,
                 mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Refined Interleaved Global Fusion Map v5.

        Args:
            n_qubits (int): Number of qubits. For execution on a 10-qubit simulator, n_qubits should be 10.
            delta (float, optional): Scaling factor for the pre-skip RX rotation. Default is 0.5.
            alpha (float, optional): Scaling factor for the RX rotation in the first mini rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ rotation in the first mini rotation block. Default is 0.5.
            kappa (float, optional): Scaling factor for the immediate RX skip rotation. Default is 0.5.
            theta (float, optional): Scaling factor for the RY rotation in the second mini rotation block. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift (R_phi) in the second mini rotation block. Default is 0.5.
            kappa2 (float, optional): Scaling factor for the secondary RX skip rotation. Default is 0.5.
            mu (float, optional): Scaling factor for the terminal RX skip rotation. Default is 0.5.
            reps (int, optional): Number of layers. The input dimension must be reps * n_qubits (default 8 * 10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta
        self.alpha: float = alpha
        self.beta: float = beta
        self.kappa: float = kappa
        self.theta: float = theta
        self.lam: float = lam
        self.kappa2: float = kappa2
        self.mu: float = mu
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Refined Interleaved Global Fusion Map v5.

        The input vector of shape (reps * n_qubits,) is divided into layers. For each layer, the following operations are applied in sequence:
          1. Pre-skip Stage: RX(delta * x) on each qubit for immediate re-uploading of raw data.
          2. First Mini Rotation Block: RX(alpha * x) followed by RZ(beta * x) on each qubit.
          3. Immediate RX Skip: RX(kappa * x) on each qubit.
          4. Local Entanglement Block: A CZ ring connecting each qubit with its adjacent neighbor (with wrap-around).
          5. Second Mini Rotation Block: RY(theta * x) followed by PhaseShift(lam * x) on each qubit.
          6. Secondary RX Skip: RX(kappa2 * x) on each qubit.
          7. Global Entanglement Block: All-to-all CZ gates between every pair of qubits.
          8. Terminal RX Skip: RX(mu * x) on each qubit.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each feature must be normalized to the range [0.0, 1.0].
        """
        # Verify that the input dimension matches the expected dimension
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        # Process each layer sequentially
        for layer in range(self.reps):
            start = layer * self.n_qubits

            # 1. Pre-skip Stage: Apply RX(delta * x) to directly re-upload raw data
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.delta * x[start + qubit], wires=[qubit])

            # 2. First Mini Rotation Block: Apply RX(alpha * x) then RZ(beta * x)
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.alpha * x[start + qubit], wires=[qubit])
                qml.RZ(phi=self.beta * x[start + qubit], wires=[qubit])

            # 3. Immediate RX Skip: Apply RX(kappa * x)
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.kappa * x[start + qubit], wires=[qubit])

            # 4. Local Entanglement Block: Implement a CZ ring (nearest-neighbor entanglement with wrap-around)
            for qubit in range(self.n_qubits):
                partner = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, partner])

            # 5. Second Mini Rotation Block: Apply RY(theta * x) then PhaseShift(lam * x)
            for qubit in range(self.n_qubits):
                qml.RY(phi=self.theta * x[start + qubit], wires=[qubit])
                qml.PhaseShift(phi=self.lam * x[start + qubit], wires=[qubit])

            # 6. Secondary RX Skip: Apply RX(kappa2 * x)
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.kappa2 * x[start + qubit], wires=[qubit])

            # 7. Global Entanglement Block: Apply all-to-all CZ gates for long-range interactions
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 8. Terminal RX Skip: Apply RX(mu * x) to reinforce the originally uploaded data
            for qubit in range(self.n_qubits):
                qml.RX(phi=self.mu * x[start + qubit], wires=[qubit])
