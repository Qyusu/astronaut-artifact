import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicMapWithIQRBasedMultiplierSoftEntanglementInterpolation(BaseFeatureMap):
    """
    Cyclic Map with IQR-Based Multiplier & Soft Entanglement Interpolation

    This feature map processes an 80-dimensional input by reordering the features using fixed PCA loadings, 
    normalizing them to the range [-1, 1], and splitting them into 8 cycles on a 10-qubit device. 
    
    For each cycle j (j = 1, ..., 8):
      - The 10 features assigned to the cycle are used to compute local variances (squared deviations 
        from the cycle mean).
      - The 25th and 75th percentiles (v_IQR_min and v_IQR_max) of these variances are calculated.
      - The average variance μ_j is then mapped linearly to a rotation multiplier α_j via:
            α_j = ((π - π/6) / (v_IQR_max - v_IQR_min)) * (μ_j - v_IQR_min) + π/6
        with a safeguard in case v_IQR_max equals v_IQR_min and the result is clamped to [π/6, π].
      - A rotation gate is applied on each qubit using an angle equal to α_j multiplied by the corresponding 
        normalized feature value. The rotation gate is chosen cyclically from {RZ, RX, RY}.
      - The total variance (aggregated over the cycle) is used to compute a baseline blending parameter β_j
        as:
            β_j = clamp((cycle_total_variance - T_low) / (T_high - T_low), 0, 1)
      - A pre-calibrated noise factor γ is incorporated to yield the effective blending parameter:
            β̂_j = clamp(γ · β_j, 0, 1)
      - The entanglement layer is constructed by applying a star-type connectivity (CNOT from qubit 0 to all others)
        and then softly interpolating towards full connectivity among the non-hub qubits by adding 
        ControlledPhaseShift gates with angles proportional to β̂_j.
      
    The overall unitary is given by applying, sequentially for each cycle, the entanglement layer followed by the 
    rotation layer.
    """

    def __init__(self, n_qubits: int = 10, n_cycles: int = 8, T_low: float = 0.2, T_high: float = 0.8, gamma: float = 0.9) -> None:
        """Initialize the Cyclic Map with IQR-Based Multiplier & Soft Entanglement Interpolation.

        Args:
            n_qubits (int): Number of qubits; must be 10 for this design.
            n_cycles (int): Number of cycles; n_qubits * n_cycles must equal 80.
            T_low (float): Lower threshold for baseline blending parameter calculation.
            T_high (float): Upper threshold for baseline blending parameter calculation.
            gamma (float): Pre-calibrated noise factor for blending parameter modulation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")
        
        self.T_low: float = T_low
        self.T_high: float = T_high
        self.gamma: float = gamma

        # Fixed reordering based on predetermined PCA loadings (non-trainable).
        # Here, a simple cyclic shift is used as an example.
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 3)

        # Define rotation gates to cycle through: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.
        
        Process:
          1. Reorder the 80-dimensional input using fixed PCA loadings.
          2. Normalize the reordered features to the range [-1, 1].
          3. Partition the normalized vector into n_cycles segments (each with n_qubits features).
          4. For each cycle:
             a. Compute local variances (squared deviations from the cycle mean) and derive robust statistics
                (25th and 75th percentiles).
             b. Map the average variance μ_j to a rotation multiplier α_j in the interval [π/6, π] via:
                    α_j = ((π - π/6) / (v_IQR_max - v_IQR_min)) * (μ_j - v_IQR_min) + π/6
             c. Apply a rotation gate (cyclically selected from {RZ, RX, RY}) on each qubit with angle = α_j * feature_value.
             d. Compute the aggregated cycle variance and derive a baseline blending parameter β_j using:
                    β_j = clamp((cycle_total_variance - T_low) / (T_high - T_low), 0, 1)
             e. Incorporate the noise factor γ to obtain an effective blending parameter:
                    effective_beta = clamp(γ · β_j, 0, 1)
             f. Construct the entanglement layer:
                - Always apply star-type entanglement: a CNOT from qubit 0 to each of the other qubits.
                - Softly interpolate towards full connectivity among non-hub qubits by applying ControlledPhaseShift gates
                  between each pair (i, j) (with i, j ∈ {1, …, 9}) with rotation angle = effective_beta · π.
          
        Args:
            x (np.ndarray): Input sample with 80 features (originally in [0, 1]).
        """
        # Step 1: Reorder the input using fixed PCA loadings
        x_reordered: np.ndarray = x[self.reorder_indices]

        # Step 2: Normalize features to the range [-1, 1]
        x_normalized: np.ndarray = 2 * x_reordered - 1

        # Process each cycle sequentially on the 10-qubit system
        for cycle in range(self.n_cycles):
            start_idx: int = cycle * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            cycle_features: np.ndarray = x_normalized[start_idx:end_idx]  # 10 features for this cycle

            # Compute the mean of the cycle's features and their local variances (squared deviations)
            cycle_mean: float = np.mean(cycle_features)
            local_variances: np.ndarray = (cycle_features - cycle_mean) ** 2

            # Compute the average variance (μ_j) for this cycle
            mu_j: float = np.mean(local_variances)

            # Compute the 25th (v_IQR_min) and 75th (v_IQR_max) percentiles of the variances
            v_IQR_min: float = np.percentile(local_variances, 25)
            v_IQR_max: float = np.percentile(local_variances, 75)

            # Compute the rotation multiplier α_j, with safeguard if v_IQR_max equals v_IQR_min
            if np.isclose(v_IQR_max, v_IQR_min):
                alpha_j: float = np.pi / 6
            else:
                alpha_j = ((np.pi - (np.pi / 6)) / (v_IQR_max - v_IQR_min)) * (mu_j - v_IQR_min) + (np.pi / 6)
                alpha_j = np.clip(alpha_j, a_min=(np.pi / 6), a_max=np.pi)

            # Select the rotation gate for this cycle (cycling over {RZ, RX, RY})
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]

            # Apply the rotation gate on each qubit with angle = α_j * (feature value)
            for q in range(self.n_qubits):
                angle: float = alpha_j * cycle_features[q]
                rotation_gate(phi=angle, wires=[q])

            # Compute the aggregated variance for the cycle
            cycle_total_variance: float = np.sum(local_variances)

            # Compute the baseline blending parameter β_j
            beta_j: float = np.clip((cycle_total_variance - self.T_low) / (self.T_high - self.T_low), 0, 1)

            # Incorporate the noise factor γ to obtain the effective blending parameter
            effective_beta: float = np.clip(self.gamma * beta_j, 0, 1)

            # Entanglement Layer:
            # 1. Apply star-type entanglement: CNOT from qubit 0 to all other qubits
            for q in range(1, self.n_qubits):
                qml.CNOT(wires=[0, q])

            # 2. Soft entanglement interpolation: for each pair among non-hub qubits (1 to 9), apply ControlledPhaseShift
            #    with an angle modulated by the effective blending parameter
            for i in range(1, self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=effective_beta * np.pi, wires=[i, j])
