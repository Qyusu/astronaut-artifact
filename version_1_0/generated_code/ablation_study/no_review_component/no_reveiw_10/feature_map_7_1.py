import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports if necessary can be added below this line


class NestedResidualDualEntanglementMapV3(BaseFeatureMap):
    """
    Nested Residual Dual-Entanglement Map v3

    This feature map encodes an 80-dimensional input vector into a quantum state on a 10-qubit
    system by dividing the input into 8 layers. For each layer (l = 0,...,7), 10 features
    (x[10*l] ... x[10*l+9]) are mapped onto the 10 qubits using the following sequence of operations:
      1. Pre-skip Stage: Each qubit receives an RX rotation with angle δ * x, directly injecting the raw data.
      2. Core Rotation Block: Each qubit undergoes a sequential set of rotations:
           RX   (α * x)
           RZ   (β * x)
           RY   (θ * x)
           Rφ   (λ * x)  [implemented as a PhaseShift gate]
      3. Entanglement Layers:
           U_local:  A ring of CZ gates between adjacent qubits (i.e. qubit j with (j+1) mod 10).
           U_inter:  CZ gates connecting qubits separated by two indices (i.e. qubit j with (j+2) mod 10).
           U_global: All-to-all CZ gates among all pairs of qubits, capturing global correlations.
      4. Final Skip Stage: Each qubit is again rotated by RX with angle μ * x to reinforce the original signal.

    The complete transformation for each layer l is given by:
      |Φ(x)⟩ = (⊗ RX(μ * x_{10l+j})) · U_global · U_inter · U_local · (⊗ [PhaseShift(λ * x_{10l+j}) · RY(θ * x_{10l+j}) · RZ(β * x_{10l+j}) · RX(α * x_{10l+j})]) · (⊗ RX(δ * x_{10l+j})) |0⟩^(⊗10)

    Note: This implementation uses fixed linear mappings for rotation angles and non-trainable encoding.
    The design is hardware-aware and is structured to enhance kernel discriminability while mitigating issues such as barren plateaus.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, delta: float = 0.5,
                 theta: float = 0.5, lam: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Nested Residual Dual-Entanglement Map v3.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            alpha (float, optional): Scaling factor for the RX gate in the core rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ gate in the core rotation block. Default is 0.5.
            delta (float, optional): Scaling factor for the pre-skip RX rotation. Default is 0.5.
            theta (float, optional): Scaling factor for the RY gate in the core rotation block. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift (Rφ) gate in the core rotation block. Default is 0.5.
            mu (float, optional): Scaling factor for the final skip RX rotation. Default is 0.5.
            reps (int, optional): Number of layers. The expected input dimension is reps * n_qubits (default 8 * 10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.delta: float = delta
        self.theta: float = theta
        self.lam: float = lam
        self.mu: float = mu
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Nested Residual Dual-Entanglement Map v3.

        The circuit is built layer-by-layer. For layer l (l = 0,...,reps-1), the following steps are performed on the n_qubits qubits:
          1. Pre-skip Stage: Apply RX(delta * x) on each qubit to inject raw feature data.
          2. Core Rotation Block: Sequentially apply RX(alpha * x), RZ(beta * x), RY(theta * x), and PhaseShift(lam * x)
             on each qubit.
          3. U_local Entanglement: Apply CZ gates in a ring (each qubit with its adjacent qubit).
          4. U_inter Entanglement: Apply CZ gates connecting each qubit with the qubit two indices ahead (modulo n_qubits).
          5. U_global Entanglement: Apply all-to-all CZ gates among all distinct qubit pairs.
          6. Final Skip Stage: Apply RX(mu * x) on each qubit to reinforce the input signal.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each element is assumed to be normalized to [0.0, 1.0].
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Pre-skip Stage: Apply RX(delta * x) on each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. Core Rotation Block: Apply RX(alpha * x), RZ(beta * x), RY(theta * x), PhaseShift(lam * x) sequentially on each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])

            # 3. U_local Entanglement: Apply a ring of CZ gates between adjacent qubits
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 4. U_inter Entanglement: Apply CZ gates connecting each qubit with the qubit two positions ahead
            for qubit in range(self.n_qubits):
                partner_qubit = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, partner_qubit])

            # 5. U_global Entanglement: Apply all-to-all CZ gates among all distinct qubit pairs
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 6. Final Skip Stage: Apply RX(mu * x) on each qubit to reinforce the input signal
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.mu * feature_value, wires=[qubit])
