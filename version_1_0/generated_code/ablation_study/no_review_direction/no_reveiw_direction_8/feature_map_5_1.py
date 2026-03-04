import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class GloballyInformedDynamicCyclicFeatureMapWithFixed75thPercentileThreshold(BaseFeatureMap):
    """
    Globally Informed Dynamic Cyclic Feature Map with Fixed 75th Percentile Threshold

    This feature map implements a two-stage encoding process. In the first, global pre-encoding stage, each qubit
    is rotated around the Z axis using an angle computed as:
        (π/4) * Σ₍i=0₎⁷⁹ w₍q,i₎ x[i],
    where the weights w₍q,i₎ form a fixed circulant matrix based on offline PCA loadings.

    In the second stage, a predetermined reordering of the 80 input features is performed, grouping highly
    informative features together. The reordered features are then partitioned evenly over 8 cycles (10 features per cycle)
    using a modulo-based round-robin assignment. In each cycle j:
      - A local rotation layer is applied. Every qubit q undergoes a single-qubit rotation R₍a(j)₎ with an angle of
        αⱼ · x'ᵢ, where a(j) cycles through {Rz, Rx, Ry} and αⱼ is selected sequentially from the set
        {π, π/2, 3π/4, π/3, 2π/3}.
      - A dynamic entanglement layer Eⱼ is applied based on the average variance μⱼ of the features in the cycle.
        If μⱼ exceeds a fixed threshold τ (set as the 75th percentile of offline cycle variances), a fully connected
        entanglement (interconnecting every pair of qubits via CNOT gates) is used; otherwise, a star-type entanglement
        centered on a predetermined hub qubit is enacted.

    Overall, the circuit is constructed as:
        U(x) = U_pre(x) · ∏₍j=1₎⁸ [Eⱼ · U_rot^(j)(x')]
    """

    def __init__(self, n_qubits: int, n_cycles: int = 8, tau: float = 0.5, hub_qubit: int = 0) -> None:
        """Initialize the Globally Informed Dynamic Cyclic Feature Map with Fixed 75th Percentile Threshold.

        Args:
            n_qubits (int): Number of qubits per cycle (should match the simulator number of qubits, e.g. 10).
            n_cycles (int, optional): Number of cycles to partition the 80 features. Must satisfy n_cycles * n_qubits = 80. Default is 8.
            tau (float, optional): Fixed threshold (75th percentile of offline cycle variances) for entanglement decision. Default is 0.5.
            hub_qubit (int, optional): Predetermined hub qubit for star-type entanglement. Default is 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_cycles ({self.n_cycles}) * n_qubits ({self.n_qubits}) must equal 80.")
        self.tau: float = tau
        self.hub_qubit: int = hub_qubit

        # Define the set of rotation gates to cycle through: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]
        
        # Define the alpha multipliers from the set: {π, π/2, 3π/4, π/3, 2π/3}
        self.alpha_list = [np.pi, np.pi/2, 3*np.pi/4, np.pi/3, 2*np.pi/3]

        # Create a fixed circulant weight matrix based on offline PCA loadings.
        # For demonstration, we use a base vector linearly spaced between 0.1 and 1.0.
        base_vector = np.linspace(0.1, 1.0, 80)
        self.circulant_weights = np.array([np.roll(base_vector, shift=q) for q in range(self.n_qubits)])

        # Define predetermined reordering indices for the 80 features.
        # Here, a simple cyclic shift is used as a placeholder for fixed reordering based on feature importance.
        self.reorder_indices = np.roll(np.arange(80), 3)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Globally Informed Dynamic Cyclic Feature Map with Fixed 75th Percentile Threshold.

        The circuit consists of three stages:
          1. Global pre-encoding: Each qubit q is rotated with RZ using an angle (π/4) * Σ₍i=0₎⁷⁹ w₍q,i₎ * x[i].
          2. Feature reordering: The input features x are reordered using predetermined permutation indices.
          3. Cyclic encoding: The reordered features are partitioned into 8 cycles (10 features per cycle).
             In each cycle j:
               - A local rotation layer is applied, where every qubit q is rotated using the gate from {RZ, RX, RY}
                 with an angle given by αⱼ multiplied by the corresponding feature value.
               - A dynamic entanglement layer is applied. The average variance μ of the cycle's features is computed,
                 and if μ > τ, a fully connected entanglement (CNOT between every pair of qubits) is applied;
                 otherwise, a star-type entanglement with a predetermined hub qubit is used.
        
        Args:
            x (np.ndarray): Input data sample with 80 features.
        """
        # Global pre-encoding stage
        for q in range(self.n_qubits):
            # Compute the angle for qubit q: (π/4) * Σ₍i=0₎⁷⁹ (w₍q,i₎ * x[i])
            angle = (np.pi / 4) * np.dot(self.circulant_weights[q], x)
            qml.RZ(phi=angle, wires=[q])

        # Apply predetermined reordering to the input features
        x_reordered = x[self.reorder_indices]

        # Partition the reordered features into cycles and apply cyclic rotations and dynamic entanglement
        for cycle in range(self.n_cycles):
            # Select the rotation gate and alpha multiplier for this cycle
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            alpha = self.alpha_list[cycle % len(self.alpha_list)]
            
            # Determine the slice of features for the current cycle
            start_idx = cycle * self.n_qubits
            end_idx = start_idx + self.n_qubits
            cycle_features = x_reordered[start_idx:end_idx]
            
            # Apply local rotations on each qubit in this cycle
            for q in range(self.n_qubits):
                angle = alpha * cycle_features[q]
                rotation_gate(phi=angle, wires=[q])
            
            # Compute the average variance μ for this cycle (mean of squared deviations)
            mu = np.mean((cycle_features - np.mean(cycle_features))**2)
            
            # Apply dynamic entanglement based on the average variance μ and threshold τ
            if mu > self.tau:
                # Fully connected entanglement: apply CNOT between every pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type entanglement: use the predetermined hub qubit
                for target in range(self.n_qubits):
                    if target != self.hub_qubit:
                        qml.CNOT(wires=[self.hub_qubit, target])
