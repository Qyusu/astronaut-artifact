import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual Skip Phase-Interleaved Cyclic Map

    This feature map encodes an 80-dimensional (8 layers of 10 features) input vector
    into a quantum state using 10 qubits. Each layer applies the following sequence:
      1. Initial skip connection: For each qubit, an RX gate with angle (δ * x) is applied
         to immediately inject the raw feature data.
      2. Core rotation block: For each qubit, sequential rotations are applied in the order:
             RX(α * x) → RZ(β * x) → RY(θ * x) → PhaseShift(λ * x).
      3. Local entanglement: CZ gates are applied between nearest-neighbor qubits in a ring topology.
      4. Intermediate entanglement: CZ gates are applied connecting qubits that are two indices apart in a cyclic manner.
      5. Final skip connection: For each qubit, a final RX gate with angle (μ * x) is applied to re-upload
         the raw feature data.

    Overall, the layer operation for layer l (0 ≤ l ≤ 7) is given by:
      U^(l) = [ ⨂ RX(μ * x_{10l+j}) ] · U_inter^(l) · U_local^(l) · [ ⨂ (PhaseShift(λ * x_{10l+j}) RY(θ * x_{10l+j}) RZ(β * x_{10l+j}) RX(α * x_{10l+j})) ] · [ ⨂ RX(δ * x_{10l+j}) ],
    where U_local^(l) and U_inter^(l) are the local and intermediate entanglement operations, respectively.
    The final state is obtained by applying the product of these operations over all layers to |0>^(⊗10).
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, theta: float = 0.5, 
                 delta: float = 0.5, lam: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """Initialize the Dual Skip Phase-Interleaved Cyclic Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            alpha (float, optional): Scaling factor for the RX gate in the core rotation. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ gate in the core rotation. Default is 0.5.
            theta (float, optional): Scaling factor for the RY gate in the core rotation. Default is 0.5.
            delta (float, optional): Scaling factor for the initial RX skip connection. Default is 0.5.
            lam (float, optional): Scaling factor for the extra phase rotation (PhaseShift) in the core rotation. Default is 0.5.
            mu (float, optional): Scaling factor for the final RX skip connection. Default is 0.5.
            reps (int, optional): Number of layers (repetitions). The expected input dimension is reps * n_qubits (default 8 * 10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.theta: float = theta
        self.delta: float = delta
        self.lam: float = lam
        self.mu: float = mu
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dual Skip Phase-Interleaved Cyclic Map.

        The circuit is built layer-by-layer. For each of the 8 layers (for a total of 80 features),
        the following operations are performed on all 10 qubits:
          1. Apply an initial RX skip connection using the angle (δ * x).
          2. Apply the core rotation block with the sequence:
             RX(α * x) → RZ(β * x) → RY(θ * x) → PhaseShift(λ * x).
          3. Apply local entanglement by using CZ gates between each qubit and its nearest neighbor in a ring topology.
          4. Apply intermediate entanglement by using CZ gates connecting each qubit with the qubit two positions ahead (cyclic).
          5. Apply a final RX skip connection using the angle (μ * x).

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits, ), e.g., (80,) for 10 qubits and 8 layers.
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        # Process each layer
        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Initial skip connection: inject raw feature data via RX(delta * x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. Core rotation block: Apply RX(alpha * x), then RZ(beta * x), RY(theta * x), and PhaseShift(lam * x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])

            # 3. Local entanglement: Apply CZ gates in a ring topology connecting each qubit to its nearest neighbor
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 4. Intermediate entanglement: Apply CZ gates connecting each qubit to the qubit two positions ahead (cyclic)
            for qubit in range(self.n_qubits):
                partner_qubit = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, partner_qubit])

            # 5. Final skip connection: Re-upload raw feature data with RX(mu * x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.mu * feature_value, wires=[qubit])
