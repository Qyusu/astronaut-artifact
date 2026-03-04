import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class PureLocalCyclicMapWithTrimmedMeanMultiplierMappingAndCycleSpecificEntanglementThresholds(BaseFeatureMap):
    """
    Pure Local Cyclic Map with Trimmed-Mean Multiplier Mapping and Cycle-Specific Entanglement Thresholds

    This feature map performs local processing of an 80-dimensional input by reordering based on fixed PCA loadings 
    and min–max normalizing the features to the range [-1, 1]. The input is partitioned into 8 cycles assigned in a round-
    robin fashion onto 10 qubits (i.e., 10 features per cycle). For each cycle j:
      1. Compute local variances from the cycle's features (using squared deviations from the cycle mean).
      2. Calculate the average of these variances (μ_j), and determine v_min and v_max as the trimmed means
         of the lowest and highest 10% of the local variance distribution (using a trimming percentage of 10%).
      3. Map μ_j linearly to a rotation multiplier α_j between π/6 and π via the formula:
             α_j = ((π - π/6) / (v_max - v_min)) * (μ_j - v_min) + π/6
         (with safeguards to avoid division by zero).
      4. Apply a rotation layer on all qubits using a rotation gate that cycles over {RZ, RX, RY}. For qubit q in cycle j,
         the rotation angle is computed as: angle = α_j * (the corresponding normalized feature).
      5. Compute the sum of the local variances for the cycle. Compare this sum against a cycle-specific threshold τ_j.
         If the summed variance exceeds τ_j, a fully connected entanglement layer is applied (CNOT between every pair 
         of qubits). Otherwise, a star-type entanglement (with qubit 0 as the hub) is used.

    The overall unitary is given by a product of these cycle layers applied sequentially on the same 10 qubits.
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 n_cycles: int = 8, 
                 trimming_percent: float = 0.1, 
                 tau_list: Optional[List[float]] = None) -> None:
        """
        Initialize the Pure Local Cyclic Map with Trimmed-Mean Multiplier Mapping and Cycle-Specific Entanglement Thresholds.

        Args:
            n_qubits (int): Number of qubits (should be 10 for this design).
            n_cycles (int, optional): Number of cycles. The product n_qubits * n_cycles must equal 80. Defaults to 8.
            trimming_percent (float, optional): Fraction of values to use for trimmed mean calculations. Defaults to 0.1.
            tau_list (Optional[List[float]], optional): List of cycle-specific entanglement thresholds. If not provided,
                a default threshold of 5.0 is used for each cycle. Must have length equal to n_cycles.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")

        self.trimming_percent: float = trimming_percent
        if tau_list is None:
            self.tau_list = [5.0 for _ in range(self.n_cycles)]
        else:
            if len(tau_list) != self.n_cycles:
                raise ValueError(f"tau_list must have length equal to n_cycles ({self.n_cycles}).")
            self.tau_list = tau_list

        # Fixed non-trainable reordering based on PCA loadings (example: a constant cyclic shift)
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 5)  

        # Define rotation gates to cycle through: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create quantum circuit of the feature map.

        Steps:
          1. Reorder the 80-dimensional input x using fixed PCA-based ordering and normalize to [-1, 1].
          2. Partition the normalized vector into n_cycles blocks (each of size n_qubits).
          3. For each cycle:
             a. Compute the cycle's local variances: for each feature, (feature - mean)^2.
             b. Let μ_j be the mean of these local variances.
             c. Compute v_min and v_max as the trimmed means of the lowest and highest trimming_percent of the local variances.
             d. Map μ_j linearly to a rotation multiplier α_j in the range [π/6, π] via:
                    α_j = ((π - π/6) / (v_max - v_min)) * (μ_j - v_min) + π/6
                (with clipping to avoid division by zero and to stay within bounds).
             e. Choose a rotation gate from {RZ, RX, RY} cyclically and apply it to each qubit in the cycle with the
                rotation angle = α_j * (feature value).
             f. Compute the sum of local variances for the cycle and compare against the cycle-specific threshold τ_j.
                If the sum exceeds τ_j, apply fully connected entanglement (CNOT between every pair of qubits);
                otherwise, apply a star-type entanglement (CNOTs from qubit 0 to all others).

        Args:
            x (np.ndarray): Input sample with 80 features (normalized originally to [0, 1]).
        """
        # Reorder the input using fixed PCA-based ordering
        x_reordered: np.ndarray = x[self.reorder_indices]
        
        # Normalize features to the range [-1, 1]
        x_normalized: np.ndarray = 2 * x_reordered - 1
        
        # Iterate over each cycle
        for cycle in range(self.n_cycles):
            start_idx: int = cycle * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            cycle_features: np.ndarray = x_normalized[start_idx:end_idx]

            # Compute the mean of the cycle features
            cycle_mean: float = np.mean(cycle_features)
            
            # Compute local variances for each feature in the cycle (squared deviations)
            local_variances: np.ndarray = (cycle_features - cycle_mean) ** 2
            
            # Compute μ_j as the average of the local variances
            mu_j: float = np.mean(local_variances)
            
            # Sort the local variances for trimmed-mean calculations
            sorted_vars: np.ndarray = np.sort(local_variances)
            num_trim: int = max(1, int(np.ceil(self.n_qubits * self.trimming_percent)))
            
            # Compute v_min and v_max from the lower and upper trimmed portions
            v_min: float = np.mean(sorted_vars[:num_trim])
            v_max: float = np.mean(sorted_vars[-num_trim:])
            
            # Avoid division by zero; if v_max equals v_min, default to lower bound rotation
            if np.isclose(v_max, v_min):
                alpha_j: float = np.pi / 6
            else:
                alpha_j = ((np.pi - (np.pi / 6)) / (v_max - v_min)) * (mu_j - v_min) + (np.pi / 6)
                # Clip the rotation multiplier to be within [π/6, π]
                alpha_j = np.clip(alpha_j, a_min=(np.pi / 6), a_max=np.pi)
            
            # Choose the rotation gate cyclically from {RZ, RX, RY}
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            
            # Apply the rotation gate for each qubit in the cycle
            for q in range(self.n_qubits):
                # The rotation angle is the product of the multiplier and the feature value
                angle: float = alpha_j * cycle_features[q]
                rotation_gate(phi=angle, wires=[q])
            
            # Dynamic entanglement: compute the total local variance for the cycle
            cycle_total_variance: float = np.sum(local_variances)
            
            # Check against the cycle-specific threshold tau for entanglement structure
            if cycle_total_variance > self.tau_list[cycle]:
                # Fully connected entanglement: Apply CNOT for every pair of distinct qubits
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, j])
            else:
                # Star-type entanglement: Apply CNOTs from qubit 0 to all other qubits
                for q in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, q])
