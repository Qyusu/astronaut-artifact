import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PureLocalCyclicMapWithQuantileBasedMultiplierMapping(BaseFeatureMap):
    """
    Pure Local Cyclic Map with Quantile-Based Multiplier Mapping

    This feature map omits any global pre-encoding to emphasize purely local processing.
    The 80-dimensional PCA-reduced input is first non-trainably reordered based on fixed PCA loadings
    so that the most informative features are grouped together, and then min–max normalized to the range [-1,1].

    The reordered 80 features are partitioned into cycles using a modulo-based round-robin assignment across
    the qubits. For each cycle j (with j = 0, ..., n_cycles-1), the circuit applies:
      (a) A rotation layer defined as
            U_rot^(j)(x') = \bigotimes_(q=0)^(n_qubits-1) R_{a(j)}(α_j * x'_{j*n_qubits+q})
          where the rotation gate R_{a(j)} is chosen cyclically from {RZ, RX, RY} and
          the rotation multiplier is given by:
            α_j = ((π - π/4) / (q90 - q10)) * (μ_j - q10) + π/4
          with μ_j computed as the variance of the cycle's features, and q10 and q90 representing
          the offline determined 10th and 90th percentiles of cycle variances.

      (b) A dynamic entanglement layer E_j which is chosen based on a simple aggregated metric of the cycle:
          Let M_j = \sum_(q=0)^(n_qubits-1) |x'_{j*n_qubits+q} - mean(x'_cycle)|.
          Then,
            if M_j > τ (a fixed threshold), apply a fully connected CNOT network over the qubits:
                for every pair 0 ≤ i < j < n_qubits, apply CNOT(i, j).
            else, apply a star-type entanglement structure:
                for q = 1,..., n_qubits-1, apply CNOT(0, q).

    The overall unitary is:
         U(x) = \prod_(j=0)^(n_cycles-1) (E_j \cdot U_rot^(j)(x'))
    yielding the kernel K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    """

    def __init__(self, n_qubits: int = 10, n_cycles: int = 8, tau: float = 6.0, q10: float = 0.05, q90: float = 0.2) -> None:
        """
        Initialize the Pure Local Cyclic Map with Quantile-Based Multiplier Mapping feature map.

        Args:
            n_qubits (int): Number of qubits. (n_qubits * n_cycles must equal 80.)
            n_cycles (int, optional): Number of cycles for partitioning the 80 features. Defaults to 8.
            tau (float, optional): Threshold for selecting the entanglement structure. Defaults to 6.0.
            q10 (float, optional): Offline determined 10th percentile of cycle variances. Defaults to 0.05.
            q90 (float, optional): Offline determined 90th percentile of cycle variances. Defaults to 0.2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")

        self.tau: float = tau
        self.q10: float = q10
        self.q90: float = q90

        # Fixed non-trainable reordering indices based on PCA loadings (example: cyclic shift)
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 3)

        # Define rotation gates to cycle through for local encoding: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create quantum circuit of the Pure Local Cyclic Map with Quantile-Based Multiplier Mapping feature map.

        Steps:
          1. Reorder the input x using fixed PCA-based ordering and normalize to [-1,1].
          2. Partition the resulting 80-dimensional vector into n_cycles blocks (each of size n_qubits).
          3. For each cycle:
             a. Compute the cycle variance μ_j and map it to a rotation multiplier α_j in the range [π/4, π].
             b. Select a rotation gate from {RZ, RX, RY} cyclically and apply it to each qubit with an angle = α_j * (feature value).
             c. Compute an aggregated metric M_j as the sum of absolute deviations of the cycle features from their mean.
             d. Based on M_j compared to the threshold τ, apply a dynamic entanglement layer:
                - If M_j > τ: Apply fully connected entanglement (CNOTs for every pair i < j).
                - Otherwise: Apply star-type entanglement (CNOTs from qubit 0 to all others).

        Args:
            x (np.ndarray): Input sample with 80 features, originally in [0,1].
        """
        # Reorder x using fixed PCA-based ordering
        x_reordered: np.ndarray = x[self.reorder_indices]
        
        # Normalize the reordered features to the range [-1, 1]
        x_local: np.ndarray = 2 * x_reordered - 1
        
        # Process each cycle
        for cycle in range(self.n_cycles):
            start_idx: int = cycle * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            cycle_features: np.ndarray = x_local[start_idx:end_idx]
            
            # Compute cycle variance μ_j
            mu_j: float = np.var(cycle_features)
            
            # Map μ_j to a rotation multiplier α_j using offline bounds q10 and q90
            alpha_j: float = ((np.pi - (np.pi/4)) / (self.q90 - self.q10)) * (mu_j - self.q10) + (np.pi/4)
            # Clip α_j to remain in [π/4, π]
            alpha_j = np.clip(alpha_j, a_min=(np.pi/4), a_max=np.pi)
            
            # Select the rotation gate cyclically from {RZ, RX, RY}
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            
            # Apply the local rotation for each qubit in this cycle
            for q in range(self.n_qubits):
                angle_local: float = alpha_j * cycle_features[q]
                rotation_gate(phi=angle_local, wires=[q])
            
            # Dynamic entanglement layer
            # Compute aggregated metric M_j as the sum of absolute deviations from the mean
            cycle_mean: float = np.mean(cycle_features)
            aggregated_metric: float = np.sum(np.abs(cycle_features - cycle_mean))
            
            # If the aggregated metric exceeds tau, use a fully connected CNOT network
            if aggregated_metric > self.tau:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, j])
            else:
                # Use a star-type entanglement structure: CNOTs from qubit 0 to all others
                for q in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, q])
