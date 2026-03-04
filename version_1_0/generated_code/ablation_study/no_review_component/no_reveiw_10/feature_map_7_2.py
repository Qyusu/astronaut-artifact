import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class InterleavedGlobalFusionMapV3(BaseFeatureMap):
    """
    Interleaved Global Fusion Map v3

    This feature map encodes an 80-dimensional input vector into a quantum state on a 10-qubit
    system by cyclically dividing the input into 8 layers (with 10 features per layer). For each layer,
    the following sequence of operations is applied on the 10 qubits:
      1. Initial Skip Stage: Each qubit is rotated by RX with angle δ * x to immediately re-upload the raw feature data.
      2. First Mini Rotation Block: Each qubit is sequentially rotated by RX (angle α * x) followed by RZ (angle β * x),
         preliminary encoding the data.
      3. Local Entanglement Block: A ring of CZ gates is applied between adjacent qubits (qubit j with qubit (j+1) mod n_qubits).
      4. Second Mini Rotation Block: Each qubit is rotated by RY (angle θ * x) followed by a Rφ gate implemented as a PhaseShift
         (angle λ * x) to further modify the state.
      5. Intermediate Entanglement Block: CZ gates are applied connecting each qubit with the qubit two indices ahead
         (i.e. qubit j with qubit (j+2) mod n_qubits) to capture intermediate-range interactions.
      6. Terminal Skip Stage: A final RX rotation with angle μ * x is applied on each qubit to reinforce the original
         feature signal.

    The complete transformation for each layer l is given by:
      |Φ(x)⟩ = (⊗ RX(μ * x_{10l+j})) · U_inter^{(l)} · (⊗ [RY(θ * x_{10l+j}) · PhaseShift(λ * x_{10l+j})]) ·
               U_local^{(l)} · (⊗ [RZ(β * x_{10l+j}) · RX(α * x_{10l+j})]) · (⊗ RX(δ * x_{10l+j})) |0⟩^(⊗10)

    Note: All rotation angles are computed via fixed linear scaling of the input features, ensuring non-trainable, linear encoding.
    The design is hardware-aware and suitable for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, delta: float = 0.5,
                 theta: float = 0.5, lam: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Interleaved Global Fusion Map v3.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            alpha (float, optional): Scaling factor for the RX gate in the first mini rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ gate in the first mini rotation block. Default is 0.5.
            delta (float, optional): Scaling factor for the initial RX skip rotation. Default is 0.5.
            theta (float, optional): Scaling factor for the RY gate in the second mini rotation block. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift (Rφ) gate in the second mini rotation block. Default is 0.5.
            mu (float, optional): Scaling factor for the terminal RX skip rotation. Default is 0.5.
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
        Create the quantum circuit for the Interleaved Global Fusion Map v3.

        The circuit operates layer-by-layer. For each layer l (l = 0, ..., reps-1), the following operations
        are performed on the n_qubits qubits using the corresponding segment of 10 features (x[10*l] ... x[10*l+9]):
          1. Initial Skip Stage: Apply RX(delta * x) to each qubit to re-upload raw feature information.
          2. First Mini Rotation Block: Apply RX(alpha * x) followed by RZ(beta * x) on each qubit.
          3. Local Entanglement Block: Apply CZ gates in a ring connecting each qubit to its adjacent neighbor.
          4. Second Mini Rotation Block: Apply RY(theta * x) followed by PhaseShift(lam * x) on each qubit.
          5. Intermediate Entanglement Block: Apply CZ gates connecting each qubit with the qubit two positions ahead.
          6. Terminal Skip Stage: Apply RX(mu * x) on each qubit to reinforce the feature signal.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each element is assumed to be normalized to [0.0, 1.0].
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Initial Skip Stage: Apply RX(delta * x) on each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. First Mini Rotation Block: Apply RX(alpha * x) then RZ(beta * x) on each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])

            # 3. Local Entanglement Block: Apply a CZ ring connecting each qubit with its adjacent qubit
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 4. Second Mini Rotation Block: Apply RY(theta * x) then PhaseShift(lam * x) on each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])

            # 5. Intermediate Entanglement Block: Apply CZ gates connecting each qubit with the qubit two indices ahead
            for qubit in range(self.n_qubits):
                partner_qubit = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, partner_qubit])

            # 6. Terminal Skip Stage: Apply RX(mu * x) on each qubit to reinforce the original feature signal
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.mu * feature_value, wires=[qubit])
