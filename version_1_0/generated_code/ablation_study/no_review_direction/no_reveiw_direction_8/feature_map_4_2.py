import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class PureLocalCyclicFeatureMapWithRefinedHybridEntanglement(BaseFeatureMap):
    """
    Pure Local Cyclic Feature Map with Refined Hybrid Entanglement

    This feature map distributes an 80-dimensional input evenly over 8 cycles using 10 qubits per cycle.
    In each cycle j (with j = 1,...,8), every qubit q receives a rotation by an angle given by
      θ₍q,j₎ = αⱼ * x[10*(j-1) + q + 1],
    where the rotation gate cycles through {RZ, RX, RY} and the multiplier αⱼ is chosen sequentially
    from the set {π, π/2, 3π/4, π/3} (repeating when necessary).

    After the local rotation layer in each cycle, an entanglement layer Eⱼ is applied based on a dynamic rule:
      if the sum of the feature variances for the cycle exceeds a threshold τ, then a fully connected
      entanglement layer (CNOT between every pair of qubits) is used; otherwise, a star-type layer
      (with qubit 0 as hub connecting to all others) is implemented.

    Overall, the circuit is constructed as:

         U(x) = ∏₍j=1₎⁸ [Eⱼ · (⊗₍q=0₎⁹ R₍a(j)₎(αⱼ * x_{10*(j-1)+q+1}))]

    The kernel is given by K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    """

    def __init__(self, n_qubits: int, n_cycles: int = 8, tau: float = 1.0) -> None:
        """
        Initialize the Pure Local Cyclic Feature Map with Refined Hybrid Entanglement.

        Args:
            n_qubits (int): Number of qubits per cycle. For an 80-dimensional input distributed over cycles,
                            it must hold that n_cycles * n_qubits = 80.
            n_cycles (int, optional): Number of encoding cycles. Default is 8.
            tau (float, optional): Threshold for the entanglement decision based on the sum of feature variances in a cycle.
                                   If the sum exceeds tau, a fully connected entanglement layer is applied;
                                   otherwise, a star-type entanglement layer is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        self.tau: float = tau

        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_cycles ({self.n_cycles}) * n_qubits ({self.n_qubits}) must equal 80.")

        # Define the rotation gates to cycle through: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

        # Define the multipliers α_j for rotations; they are chosen sequentially from the set
        self.alpha_list = [np.pi, np.pi/2, 3*np.pi/4, np.pi/3]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Pure Local Cyclic Feature Map with Refined Hybrid Entanglement.

        The circuit is constructed in cycles. For each cycle (0-indexed for implementation):
          1. Determine the rotation gate (cycling through {RZ, RX, RY}) and the multiplier α for that cycle.
          2. For each qubit q, apply a local rotation with angle θ = α * (feature corresponding to q in this cycle).
             The feature index follows a modulo-based round-robin assignment over the 80 features.
          3. Compute the sum of the squared deviations (a measure of variance) of the cycle's features.
          4. Based on the computed sum, decide the entanglement scheme:
             - If the sum exceeds the threshold τ, apply a fully connected entanglement layer (CNOT between every pair of qubits).
             - Otherwise, apply a star-type entanglement layer with qubit 0 as the hub.

        Args:
            x (np.ndarray): Input data sample with 80 features (e.g., PCA-reduced MNIST data).
        """
        for cycle in range(self.n_cycles):
            # Select the rotation gate and multiplier for this cycle
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            alpha = self.alpha_list[cycle % len(self.alpha_list)]

            # Determine the block of 10 features for this cycle
            start_idx = cycle * self.n_qubits
            end_idx = start_idx + self.n_qubits
            cycle_features = x[start_idx:end_idx]

            # Apply local rotations on each qubit with the selected gate
            for q in range(self.n_qubits):
                angle = alpha * cycle_features[q]
                rotation_gate(phi=angle, wires=[q])

            # Compute the sum of the feature variances for this cycle
            # Here, variance for the cycle is approximated as the sum of squared deviations from the mean
            variance_sum = np.sum((cycle_features - np.mean(cycle_features))**2)

            # Apply dynamic entanglement based on the variance sum
            if variance_sum > self.tau:
                # Fully connected entanglement: apply CNOT gates between every pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type entanglement: use qubit 0 as the hub
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])
