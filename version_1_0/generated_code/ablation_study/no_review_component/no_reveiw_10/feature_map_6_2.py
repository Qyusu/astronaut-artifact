import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Residual-Interleaved Fusion Map

    This feature map encodes an 80-dimensional input vector into a quantum state on a 10-qubit
    system by dividing the input into 8 layers. For each layer, the following operations are applied:
      1. An initial RX rotation (with angle δ · x) acts as a skip connection to re-upload raw data.
      2. First half encoding: Each qubit undergoes RX (α · x) followed by RZ (β · x) rotations.
      3. Local entanglement (U_local): A ring of CZ gates is applied between adjacent qubits (modulo 10).
      4. Second half encoding: Each qubit undergoes RY (θ · x) followed by a PhaseShift
         (representing Rφ with angle λ · x) rotation.
      5. Intermediate entanglement (U_inter): CZ gates connect each qubit with the one two positions ahead (modulo 10).
      6. A terminal RX rotation (with angle μ · x) reinforces the original signal.

    The overall circuit for each layer l (l = 0,...,7) is given by:
      |Φ(x)⟩ = (⊗₍ⱼ₌₁₎¹⁰ RX(μ*x₍₁₀l₊ⱼ₎)) · U_inter^(l) · (⊗₍ⱼ₌₁₎¹⁰ [PhaseShift(λ*x₍₁₀l₊ⱼ₎) · RY(θ*x₍₁₀l₊ⱼ₎)]) ·
               U_local^(l) · (⊗₍ⱼ₌₁₎¹⁰ [RZ(β*x₍₁₀l₊ⱼ₎) · RX(α*x₍₁₀l₊ⱼ₎) · RX(δ*x₍₁₀l₊ⱼ₎)]) |0⟩^(⊗10).

    Note: The ordering in the circuit is implemented sequentially as described in the text.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, delta: float = 0.5,
                 theta: float = 0.5, lam: float = 0.5, mu: float = 0.5, reps: int = 8) -> None:
        """
        Initialize the Hybrid Residual-Interleaved Fusion Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the simulator).
            alpha (float, optional): Scaling factor for the RX gate in the first half. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ gate in the first half. Default is 0.5.
            delta (float, optional): Scaling factor for the initial RX skip rotation. Default is 0.5.
            theta (float, optional): Scaling factor for the RY gate in the second half. Default is 0.5.
            lam (float, optional): Scaling factor for the PhaseShift (Rφ) gate in the second half. Default is 0.5.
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
        Create the quantum circuit for the Hybrid Residual-Interleaved Fusion Map.

        The circuit is constructed layer-by-layer. For each layer (l = 0,...,reps-1), the following
        sequence is applied on the 10 qubits:
          1. Initial Skip Connection: For each qubit, apply RX(δ * x) to re-upload raw feature data.
          2. First Half Encoding: For each qubit, apply RX(α * x) followed by RZ(β * x) rotations.
          3. Local Entanglement (U_local): Apply CZ gates in a ring topology between adjacent qubits.
          4. Second Half Encoding: For each qubit, apply RY(θ * x) followed by PhaseShift(λ * x).
          5. Intermediate Entanglement (U_inter): Apply CZ gates connecting each qubit with the one two positions ahead.
          6. Terminal Skip Connection: For each qubit, apply RX(μ * x) to reinforce the original data.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits,), e.g., (80,).
                            Each element is assumed to be normalized to [0.0, 1.0].
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Initial Skip Connection: Re-upload raw data using RX(delta * x)
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. First Half Encoding: Apply RX(alpha * x) then RZ(beta * x) on each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])

            # 3. Local Entanglement (U_local): Apply CZ gates in a ring (neighbor entanglement)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # 4. Second Half Encoding: Apply RY(theta * x) then PhaseShift(lam * x) on each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])

            # 5. Intermediate Entanglement (U_inter): Apply CZ gates connecting qubit j with (j+2) mod n_qubits
            for qubit in range(self.n_qubits):
                partner_qubit = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, partner_qubit])

            # 6. Terminal Skip Connection: Apply RX(mu * x) to reinforce the original data
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.mu * feature_value, wires=[qubit])
