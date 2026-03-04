import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Dual Skip Phase-Interleaved Cyclic Map v2

    This feature map encodes an 80-dimensional input vector into a quantum state by dividing
    the data into 8 layers (each corresponding to 10 features) for a 10-qubit system. For each layer l,
    the following operations are applied sequentially on each qubit j (with index computed as 10*l+j):
      1. Pre-skip step: RX(δ * x) to directly inject raw feature data.
      2. Core extended rotation block: A sequence of rotations:
             RX(α * x) → RZ(β * x) → RY(θ * x) → PhaseShift(λ * x) → RZ(ω * x).
      3. Dual entanglement:
             U_local: Apply CZ between each qubit and its nearest neighbor in a ring topology.
             U_inter: Apply CZ between each qubit and the qubit two positions ahead (cyclic).
      4. Terminal skip step: RX(μ * x) to reinforce the original information.

    The final quantum state is obtained by applying these operations sequentially to |0⟩^(⊗10).
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, theta: float = 0.5,
                 delta: float = 0.5, lam: float = 0.5, omega: float = 0.5, mu: float = 0.5,
                 reps: int = 8) -> None:
        """
        Initialize the Optimized Dual Skip Phase-Interleaved Cyclic Map v2.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            alpha (float, optional): Scaling factor for the RX gate in the core block. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ gate in the core block. Default is 0.5.
            theta (float, optional): Scaling factor for the RY gate in the core block. Default is 0.5.
            delta (float, optional): Scaling factor for the pre-skip RX gate. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift gate in the core block. Default is 0.5.
            omega (float, optional): Scaling factor for the second RZ gate in the core block. Default is 0.5.
            mu (float, optional): Scaling factor for the terminal RX skip gate. Default is 0.5.
            reps (int, optional): Number of layers. The expected input dimension is reps * n_qubits (default 8*10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.theta: float = theta
        self.delta: float = delta
        self.lam: float = lam
        self.omega: float = omega
        self.mu: float = mu
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Optimized Dual Skip Phase-Interleaved Cyclic Map v2.

        The circuit is constructed layer-by-layer. For each layer l (0 ≤ l ≤ reps-1),
        the following sequence is applied on the 10 qubits:
          1. Pre-skip step: Apply RX(δ * x) on each qubit to inject raw feature data.
          2. Core extended rotation block on each qubit:
                RX(α * x) → RZ(β * x) → RY(θ * x) → PhaseShift(λ * x) → RZ(ω * x).
          3. Dual entanglement operations:
                U_local: CZ gate between qubit j and (j+1) mod n_qubits (ring topology).
                U_inter: CZ gate between qubit j and (j+2) mod n_qubits (cyclic intermediate connectivity).
          4. Terminal skip step: Apply RX(μ * x) on each qubit to reinforce the original data.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                          Each element is assumed to be normalized.
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Pre-skip step: Inject raw feature data via RX(delta * x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. Core extended rotation block:
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])
                qml.RZ(phi=self.omega * feature_value, wires=[qubit])

            # 3a. U_local entanglement: Nearest-neighbor CZ gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 3b. U_inter entanglement: CZ gates connecting qubit j with (j+2) mod n_qubits
            for qubit in range(self.n_qubits):
                partner_qubit = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, partner_qubit])

            # 4. Terminal skip step: Re-upload raw feature data with RX(mu * x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.mu * feature_value, wires=[qubit])
