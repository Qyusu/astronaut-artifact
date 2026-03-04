import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class PureLocalReorderedCyclicFeatureMapWithExtendedMultipliersAndFixed75thPercentileEntanglement(BaseFeatureMap):
    """
    Pure Local Reordered Cyclic Feature Map with Extended Multipliers and Fixed 75th Percentile Entanglement
    
    This feature map implements a strictly local, non-trainable transformation of an 80-dimensional PCA-reduced input.
    The input is first non-trainably reordered based on fixed PCA loadings, grouping highly important features.
    The reordered 80-dimensional vector is partitioned into 8 cycles (each containing 10 features, corresponding to 10 qubits).
    In each cycle j (j = 0,...,7), the following operations are applied:
      - Each qubit q is rotated by a single-qubit gate chosen cyclically from {RZ, RX, RY} with an angle computed as
        θ = α_j * x', where α_j is drawn sequentially from the extended set {π, π/2, 3π/4, π/3, 2π/3}.
      - An entanglement layer is then applied. The decision for the entanglement configuration is based on the sum of
        the feature variances in the current cycle. Specifically, if the sum of variances exceeds a fixed threshold τ
        (robustly set as the 75th percentile of cycle variances from offline statistics), a fully connected entanglement
        (CNOT between every pair of qubits) is enacted; otherwise, a star-type entanglement centered on a predetermined
        hub qubit is used.
    
    Overall, the unitary transformation is given by:
       U(x) = ∏₍j=0₎⁷ [E_j · U_rot^(j)(x')]
    where U_rot^(j)(x') = ⨂₍q=0₎⁹ R_{a(j)}(α_j · x'_{10*j+q}), and the entanglement layer E_j is chosen based on the
    sum of variances of the features in cycle j.
    
    Note: The design is strictly linear and non-trainable.
    """

    def __init__(self, n_qubits: int, n_cycles: int = 8, tau: float = 0.5, hub_qubit: int = 0) -> None:
        """Initialize the Pure Local Reordered Cyclic Feature Map with Extended Multipliers and Fixed 75th Percentile Entanglement.

        Args:
            n_qubits (int): Number of qubits per cycle. For a complete feature map, n_qubits * n_cycles should be 80 (e.g., 10 qubits).
            n_cycles (int, optional): Number of cycles to partition the 80 features. Must satisfy n_cycles * n_qubits = 80. Default is 8.
            tau (float, optional): Fixed threshold (75th percentile of cycle variances) for deciding the entanglement configuration. Default is 0.5.
            hub_qubit (int, optional): Predetermined hub qubit for star-type entanglement configuration. Default is 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_cycles ({self.n_cycles}) * n_qubits ({self.n_qubits}) must equal 80.")
        self.tau: float = tau
        self.hub_qubit: int = hub_qubit

        # Define rotation gates cycling through RZ, RX, and RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

        # Define the extended set of multipliers: {π, π/2, 3π/4, π/3, 2π/3}
        self.alpha_list = [np.pi, np.pi/2, 3*np.pi/4, np.pi/3, 2*np.pi/3]

        # Create a fixed reordering of the 80 features based on offline PCA loadings.
        # Here, we use a simple cyclic permutation as a placeholder for the fixed non-trainable reordering.
        self.reorder_indices = np.roll(np.arange(80), 3)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Pure Local Reordered Cyclic Feature Map with Extended Multipliers and Fixed 75th Percentile Entanglement.

        This method applies a series of local rotation layers and entanglement layers over 8 cycles.
        In each cycle, the 10 features (assigned to 10 qubits) are rotated using a gate selected cyclically
        from {RZ, RX, RY} with an angle given by the product of an extended multiplier and the feature value.
        Afterwards, an entanglement layer is applied. The entanglement configuration (fully connected or star-type)
        is determined by comparing the sum of feature variances (for the cycle) with the threshold τ.

        Args:
            x (np.ndarray): Input data sample with 80 features (after PCA reduction).
        """
        # Reorder the input features according to fixed PCA loadings
        x_reordered = x[self.reorder_indices]

        # Partition the reordered features into cycles and apply local rotations and entanglement layers
        for cycle in range(self.n_cycles):
            # Determine the slice of features for the current cycle
            start_idx = cycle * self.n_qubits
            end_idx = start_idx + self.n_qubits
            cycle_features = x_reordered[start_idx:end_idx]

            # Select the rotation gate and multiplier for this cycle by cycling through the lists
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            alpha = self.alpha_list[cycle % len(self.alpha_list)]

            # Apply local rotations on each qubit in the cycle
            for q in range(self.n_qubits):
                angle = alpha * cycle_features[q]
                rotation_gate(phi=angle, wires=[q])

            # Compute the sum of variances for the current cycle as a decision metric
            # Here, we compute the sum of squared deviations from the cycle mean
            cycle_mean = np.mean(cycle_features)
            sum_variance = np.sum((cycle_features - cycle_mean)**2)

            # Apply the entanglement layer based on the sum of variances
            if sum_variance > self.tau:
                # Fully connected entanglement: apply CNOT between every distinct pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type entanglement: use the predetermined hub qubit as the central node
                for target in range(self.n_qubits):
                    if target != self.hub_qubit:
                        qml.CNOT(wires=[self.hub_qubit, target])
