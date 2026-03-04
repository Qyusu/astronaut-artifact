import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PureLocalReorderedCyclicMapWithSystematicMultiplierSchedulingAndMADBasedEntanglement(BaseFeatureMap):
    """
    Pure Local Reordered Cyclic Map with Systematic Multiplier Scheduling & MAD-Based Entanglement

    This feature map omits a global pre-encoding stage in favor of a purely local cyclic encoding approach. 
    The 80-dimensional input is first normalized via a fixed linear min–max scaling to bound features in [-1, 1].
    The normalized vector is then reordered non-trainably based on fixed PCA loadings. 
    The reordered features are distributed across multiple encoding cycles (8 cycles for 80 features on a 10-qubit system) 
    via a modulo-based round-robin assignment. In each cycle j, a rotation gate is applied on each qubit with an angle given by 
    α₍ⱼ₎ · x' where the rotation gate is cyclically chosen from {Rz, Rx, Ry}. The multiplier α₍ⱼ₎ is determined by computing a robust 
    variance measure via the median absolute deviation (MAD) for the cycle. If the MAD exceeds an adaptive threshold (τ_MAD + δ),
    a high multiplier from {2π/3, π} is selected; otherwise, a lower multiplier from {π/4, π/2, π/3} is applied. 
    Immediately following the rotation layer, an entanglement layer is applied: 
      - A fully connected entanglement (via CNOT gates among all qubit pairs) is deployed if the sum of absolute deviations 
        in the cycle exceeds (τ_MAD + δ).
      - Otherwise, a star-type entanglement is performed using a designated hub qubit.

    Overall encoding: U(x) = ∏₍j=1₎⁸ [Eⱼ · U_rot^(j)(x')],
    where U_rot^(j)(x') = ⨂ (rotation gate with angle α₍ⱼ₎·x' feature) and Eⱼ is the entanglement layer for cycle j.
    """

    def __init__(
        self,
        n_qubits: int,
        n_cycles: int = 8,
        tau_mad: float = 0.2,
        delta: float = 0.05,
        hub_qubit: int = 0
    ) -> None:
        """Initialize the Pure Local Reordered Cyclic Map with Systematic Multiplier Scheduling & MAD-Based Entanglement.

        Args:
            n_qubits (int): Number of qubits. For this feature map, n_qubits * n_cycles must equal 80 (e.g., 10 qubits and 8 cycles).
            n_cycles (int, optional): Number of encoding cycles. Default is 8.
            tau_mad (float, optional): Threshold (75th percentile threshold) for MAD-based decisions. Default is 0.2.
            delta (float, optional): Hysteresis margin for adaptive thresholding. Default is 0.05.
            hub_qubit (int, optional): Designated hub qubit for star-type entanglement. Default is 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")
        self.tau_mad: float = tau_mad
        self.delta: float = delta
        self.hub_qubit: int = hub_qubit

        # Fixed linear min–max normalization parameters
        # Assuming input features are in [0, 1], they are mapped to [-1, 1]
        self.min_vals: np.ndarray = np.zeros(80)
        self.max_vals: np.ndarray = np.ones(80)

        # Fixed reordering indices based on PCA loadings
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 3)  # Example fixed reordering

        # Define rotation gates to cycle through for each encoding layer: Rz, Rx, Ry
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

        # Define multiplier sets for rotation angles
        # High multipliers for cycles with high MAD; low multipliers otherwise
        self.high_multipliers = [2 * np.pi / 3, np.pi]
        self.low_multipliers = [np.pi / 4, np.pi / 2, np.pi / 3]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Pure Local Reordered Cyclic Map with Systematic Multiplier Scheduling & MAD-Based Entanglement.

        Steps:
          1. Apply fixed min–max normalization to map x to [-1, 1].
          2. Reorder the normalized vector non-trainably using fixed PCA loadings.
          3. Distribute the 80 features across n_cycles (8 cycles) on n_qubits (10 qubits) via a round-robin assignment.
          4. For each cycle j:
             a. Compute the cycle's median absolute deviation (MAD) and the sum of absolute deviations from the median.
             b. Select a multiplier α₍ⱼ₎ based on the condition if MAD > (tau_mad + delta): choose a high multiplier from {2π/3, π},
                otherwise choose a low multiplier from {π/4, π/2, π/3} (selected cyclically).
             c. Apply a rotation gate (cycled from {Rz, Rx, Ry}) on each qubit: angle = α₍ⱼ₎ * (assigned feature).
             d. Apply an entanglement layer: if the sum of absolute deviations exceeds (tau_mad + delta), deploy a fully connected 
                network of CNOTs across all qubit pairs; otherwise, use a star-type entanglement using the designated hub qubit.

        Args:
            x (np.ndarray): Input data sample with 80 features.
        """
        # Step 1: Fixed min–max normalization to bound features in [-1, 1]
        # Using the formula: x_bound = 2 * (x - min) / (max - min) - 1, where min=0 and max=1
        x_bound: np.ndarray = 2 * (x - self.min_vals) / (self.max_vals - self.min_vals) - 1

        # Step 2: Reorder the normalized input based on fixed PCA loadings
        x_reordered: np.ndarray = x_bound[self.reorder_indices]

        # Steps 3 & 4: Process each encoding cycle
        for cycle in range(self.n_cycles):
            start_idx: int = cycle * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            cycle_features: np.ndarray = x_reordered[start_idx:end_idx]

            # Compute the median and median absolute deviation (MAD) for the cycle
            cycle_median: float = np.median(cycle_features)
            cycle_mad: float = np.median(np.abs(cycle_features - cycle_median))

            # Compute the sum of absolute deviations for entanglement decision
            sum_abs_dev: float = np.sum(np.abs(cycle_features - cycle_median))

            # Determine multiplier set based on MAD: high multipliers if MAD exceeds (tau_mad + delta)
            if cycle_mad > (self.tau_mad + self.delta):
                multiplier_set = self.high_multipliers
            else:
                multiplier_set = self.low_multipliers
            multiplier: float = multiplier_set[cycle % len(multiplier_set)]

            # Choose the rotation gate for this cycle (rotating among RZ, RX, and RY)
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]

            # Apply local rotations on each qubit with angle = multiplier * feature_value
            for q in range(self.n_qubits):
                angle_local: float = multiplier * cycle_features[q]
                rotation_gate(phi=angle_local, wires=[q])

            # Entanglement layer decision: use fully connected CNOTs if sum_abs_dev exceeds (tau_mad + delta), otherwise star-type
            if sum_abs_dev > (self.tau_mad + self.delta):
                # Fully connected entanglement: apply CNOT between every distinct pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type entanglement: apply CNOTs with the designated hub qubit
                for target in range(self.n_qubits):
                    if target != self.hub_qubit:
                        qml.CNOT(wires=[self.hub_qubit, target])
        
        # End of circuit construction
