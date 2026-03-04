import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StreamlinedPureLocalQuantileCyclicMapWithFixedCycleThresholds(BaseFeatureMap):
    """
    Streamlined Pure Local Quantile Cyclic Map with Fixed Cycle Thresholds

    This feature map processes an 80-dimensional input by first reordering the features using fixed PCA loadings, 
    normalizing them to the range [-1, 1], and then distributing them uniformly over 8 cycles on 10 qubits.

    For each cycle j (j = 1, ..., 8):
      - The 10 features of the cycle are used to compute local variances (squared differences from the cycle mean).
      - The 10th and 90th percentiles (q10 and q90) of these variances are determined.
      - The average variance μ_j is mapped linearly to a rotation multiplier α_j in the range [π/4, π] using:
            α_j = ((π - π/4) / (q90 - q10)) * (μ_j - q10) + π/4
        with a safeguard in case q90 equals q10.
      - A rotation layer is applied on the 10 qubits using a rotation gate chosen cyclically from {RZ, RX, RY} with
        rotation angles given by α_j multiplied by the respective feature values.
      - The total variance of the cycle is computed and a modulation factor r is derived via a linear ramp:
            r = min(1, (total_variance / τ))
        where τ is a fixed threshold common to all cycles.
      - The entanglement layer is constructed by always applying a star-type connectivity (CNOT from qubit 0 to all others),
        and then continuously modulating additional entanglement among the non-hub qubits via ControlledPhaseShift gates with
        rotation angles proportional to r. At r = 0 the circuit exhibits only star connectivity, while at r = 1 it approximates
        a fully connected pattern.

    The overall unitary is obtained by sequentially applying these cycle layers on the same set of 10 qubits.
    """

    def __init__(self, n_qubits: int = 10, n_cycles: int = 8, tau: float = 5.0) -> None:
        """
        Initialize the Streamlined Pure Local Quantile Cyclic Map with Fixed Cycle Thresholds.

        Args:
            n_qubits (int): Number of qubits. Must be 10 for this design.
            n_cycles (int): Number of cycles. The product n_qubits * n_cycles must equal 80.
            tau (float): Fixed cycle threshold for entanglement (e.g., derived from the 75th percentile of offline cycle variance sums).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")
        
        self.tau: float = tau

        # Fixed reordering based on PCA loadings (non-trainable).
        # Example: a cyclic shift of indices
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 5)

        # Define the rotation gates to cycle through: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        Process:
          1. Reorder the 80-dimensional input x using fixed PCA loadings.
          2. Min–max normalize the reordered features to the range [-1, 1].
          3. Partition the normalized vector into n_cycles segments (each with n_qubits = 10 features).
          4. For each cycle:
             a. Compute local variances of the cycle features (squared deviations from the cycle mean).
             b. Determine the 10th (q10) and 90th (q90) percentiles of these variances.
             c. Compute the average variance μ_j and map it to a rotation multiplier α_j in [π/4, π] via:
                    α_j = ((π - π/4) / (q90 - q10)) * (μ_j - q10) + π/4
                (with a safeguard if q90 equals q10).
             d. Select a rotation gate from {RZ, RX, RY} (cycling through these) and apply it to each qubit with
                an angle = α_j multiplied by the corresponding normalized feature.
             e. Compute the total variance for the cycle and determine a modulation factor:
                    modulation = min(1, (total_variance / τ))
             f. Apply the entanglement layer:
                - Always apply star-type entanglement: CNOT from qubit 0 to all other qubits.
                - Additionally, for every pair of non-hub qubits (qubits 1 to 9), apply a ControlledPhaseShift gate with
                  angle = modulation * π, thereby continuously interpolating towards full connectivity.

        Args:
            x (np.ndarray): Input sample with 80 features (originally in [0, 1]).
        """
        # Step 1: Reorder the input based on fixed PCA loadings
        x_reordered: np.ndarray = x[self.reorder_indices]

        # Step 2: Normalize features to the range [-1, 1]
        x_normalized: np.ndarray = 2 * x_reordered - 1

        # Process each cycle sequentially on the same qubits
        for cycle in range(self.n_cycles):
            start_idx: int = cycle * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            cycle_features: np.ndarray = x_normalized[start_idx:end_idx]

            # Compute the mean of the cycle features
            cycle_mean: float = np.mean(cycle_features)

            # Compute local variances (squared deviations from the cycle mean)
            local_variances: np.ndarray = (cycle_features - cycle_mean) ** 2

            # Compute the average variance μ_j for the cycle
            mu_j: float = np.mean(local_variances)

            # Determine the 10th and 90th percentiles of the local variance distribution
            q10: float = np.percentile(local_variances, 10)
            q90: float = np.percentile(local_variances, 90)

            # Compute the rotation multiplier α_j
            if np.isclose(q90, q10):
                alpha_j: float = np.pi / 4
            else:
                alpha_j = ((np.pi - (np.pi / 4)) / (q90 - q10)) * (mu_j - q10) + (np.pi / 4)
                alpha_j = np.clip(alpha_j, a_min=(np.pi / 4), a_max=np.pi)

            # Select the rotation gate cyclically from {RZ, RX, RY}
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]

            # Apply the rotation gate on each qubit with an angle = α_j * (feature value)
            for q in range(self.n_qubits):
                angle: float = alpha_j * cycle_features[q]
                rotation_gate(phi=angle, wires=[q])

            # Compute the total cycle variance
            cycle_total_variance: float = np.sum(local_variances)

            # Determine the modulation factor for entanglement interpolation
            modulation: float = np.clip(cycle_total_variance / self.tau, 0.0, 1.0)

            # Entanglement Layer:
            # 1. Apply star-type entanglement: CNOT from qubit 0 to all other qubits
            for q in range(1, self.n_qubits):
                qml.CNOT(wires=[0, q])

            # 2. Apply additional entanglement among non-hub qubits using ControlledPhaseShift gates,
            #    with the rotation angle modulated continuously by the computed factor
            for i in range(1, self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=modulation * np.pi, wires=[i, j])
