import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicMapWithMADBasedMultiplierMappingAndSoftEntanglementBlending(BaseFeatureMap):
    """
    Cyclic Map with MAD-Based Multiplier Mapping and Soft Entanglement Blending

    This feature map first reorders an 80-dimensional input with fixed PCA loadings and normalizes it to [-1, 1].
    The reordered data is then distributed into 8 cycles over 10 qubits using a modulo-based round-robin scheme.
    In each cycle:
      - The cycle's 10 features (picked via modulo indexing) are used to compute their local variances (squared deviations
        from the cycle mean).
      - Robust bounds are computed from the median ± MAD of these variances, yielding v_MAD_min and v_MAD_max.
      - The average variance μ_j is mapped linearly onto a rotation range [π/4, π] to obtain a multiplier α_j:
            α_j = ((π - π/4) / (v_MAD_max - v_MAD_min)) * (μ_j - v_MAD_min) + π/4
        (with a safeguard if the bounds are equal).
      - A rotation gate (cycling through {RZ, RX, RY}) is applied on each qubit with an angle equal to α_j times
        the corresponding normalized feature value.

    After the rotation layer, the entanglement layer is applied dynamically by blending a star-type entanglement unitary
    and a fully connected entanglement unitary. For the cycle, the total variance (the sum of the local variances) is
    collected and global robust bounds (M_low and M_high) are computed (using MAD over all cycles).
    Then, the blending parameter is determined as:
            β_j = clamp((cycle_total_variance - M_low) / (M_high - M_low), 0, 1)
    and the entanglement layer is implemented by first applying a star-type connectivity (CNOT from qubit 0 to all others)
    and then supplementing it with ControlledPhaseShift gates between every pair of non-hub qubits with angle β_j·π,
    thus achieving soft entanglement blending.

    Overall, the full unitary is the product over cycles of the cycle entanglement followed by the rotation layer.
    """

    def __init__(self, n_qubits: int = 10, n_cycles: int = 8, rotation_range_lower: float = np.pi/4, rotation_range_upper: float = np.pi) -> None:
        """Initialize the feature map.
        
        Args:
            n_qubits (int): Number of qubits; for this design it must be 10.
            n_cycles (int): Number of cycles; must satisfy n_qubits * n_cycles == 80.
            rotation_range_lower (float): Lower bound for rotation angles (default π/4).
            rotation_range_upper (float): Upper bound for rotation angles (default π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")
        
        self.rotation_range_lower: float = rotation_range_lower
        self.rotation_range_upper: float = rotation_range_upper
        
        # Fixed reordering based on predetermined PCA loadings (non-trainable).
        # Here we use a simple cyclic shift as an example.
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 3)
        
        # Define rotation gates to cycle through: RZ, RX, and RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map using a MAD-based mapping and soft entanglement blending.
        
        Process:
          1. Reorder the 80-dimensional input using fixed PCA loadings.
          2. Normalize the reordered features to the range [-1, 1].
          3. Distribute the normalized features into n_cycles (8) via a modulo-based round-robin scheme over n_qubits (10).
          4. For each cycle:
             a. Compute the cycle's local variances from the 10 features and derive robust bounds using the median ± MAD.
             b. Determine the rotation multiplier α_j by linearly mapping the average variance onto [π/4, π].
             c. Apply a rotation gate (cyclically chosen from {RZ, RX, RY}) on each qubit using angle = α_j * (feature value).
          5. Compute global robust bounds (M_low and M_high) across all cycles from the cycle total variances (sum of local variances).
          6. For each cycle, compute the blending parameter β_j = clamp((cycle_total_variance - M_low) / (M_high - M_low), 0, 1).
          7. Implement the entanglement layer by applying a star-type entanglement (CNOT from qubit 0 to others) and add
             ControlledPhaseShift gates between each pair of non-hub qubits with an angle = β_j * π.
          8. The overall unitary is the product over cycles of [entanglement layer · rotation layer].
        
        Args:
            x (np.ndarray): Input data with shape (80,), originally in [0, 1].
        """
        # Step 1: Reorder the input using fixed PCA loadings
        x_reordered: np.ndarray = x[self.reorder_indices]
        
        # Step 2: Normalize features to the range [-1, 1]
        x_normalized: np.ndarray = 2 * x_reordered - 1
        
        # Lists to store per-cycle parameters
        alpha_values = []
        cycle_total_variances = []
        cycles_features = []
        
        # Step 3: Preprocess each cycle (using modulo-based round-robin assignment)
        # For modulo round-robin: for cycle j, indices = [j + n_cycles * k for k in range(n_qubits)]
        for cycle in range(self.n_cycles):
            indices = [cycle + self.n_cycles * k for k in range(self.n_qubits)]
            cycle_feats = x_normalized[indices]  # 10 features for this cycle
            cycles_features.append(cycle_feats)
            
            # Compute local statistics for rotation multiplier
            cycle_mean = np.mean(cycle_feats)
            local_vars = (cycle_feats - cycle_mean) ** 2
            total_var = np.sum(local_vars)
            cycle_total_variances.append(total_var)
            
            # Compute robust bounds using Median Absolute Deviation (MAD)
            median_lv = np.median(local_vars)
            mad_lv = np.median(np.abs(local_vars - median_lv))
            v_mad_min = median_lv - mad_lv
            v_mad_max = median_lv + mad_lv
            
            # Average variance for the cycle
            mu_j = np.mean(local_vars)
            
            # Compute rotation multiplier α_j mapping μ_j from [v_mad_min, v_mad_max] to [rotation_range_lower, rotation_range_upper]
            if np.isclose(v_mad_max, v_mad_min):
                alpha_j = self.rotation_range_lower
            else:
                alpha_j = ((self.rotation_range_upper - self.rotation_range_lower) / (v_mad_max - v_mad_min)) * (mu_j - v_mad_min) + self.rotation_range_lower
                alpha_j = np.clip(alpha_j, self.rotation_range_lower, self.rotation_range_upper)
            
            alpha_values.append(alpha_j)
        
        # Step 5: Compute global robust bounds for entanglement blending based on cycle total variances using MAD
        total_vars_arr = np.array(cycle_total_variances)
        M_med = np.median(total_vars_arr)
        M_mad = np.median(np.abs(total_vars_arr - M_med))
        M_low_global = M_med - M_mad
        M_high_global = M_med + M_mad
        
        # Step 6 & 7: For each cycle, apply rotation and entanglement layers
        for cycle in range(self.n_cycles):
            # Retrieve the features and rotation multiplier for this cycle
            cycle_feats = cycles_features[cycle]
            alpha = alpha_values[cycle]
            
            # Select the rotation gate for this cycle (cycling over {RZ, RX, RY})
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            
            # Apply rotation gates on each qubit: the feature for qubit k in this cycle is at cycle_feats[k]
            for qubit in range(self.n_qubits):
                angle = alpha * cycle_feats[qubit]
                rotation_gate(phi=angle, wires=[qubit])
            
            # Compute the blending parameter β for this cycle
            if np.isclose(M_high_global, M_low_global):
                beta = 0.0
            else:
                beta = np.clip((cycle_total_variances[cycle] - M_low_global) / (M_high_global - M_low_global), 0, 1)
            
            # Entanglement Layer:
            # a. Star-type entanglement: apply CNOT from qubit 0 (hub) to each other qubit
            for q in range(1, self.n_qubits):
                qml.CNOT(wires=[0, q])
            
            # b. Soft blending towards full connectivity: for each pair among non-hub qubits, apply ControlledPhaseShift
            for i in range(1, self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=beta * np.pi, wires=[i, j])
