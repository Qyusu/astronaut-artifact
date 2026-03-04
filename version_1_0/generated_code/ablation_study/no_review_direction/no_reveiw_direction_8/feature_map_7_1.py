import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PureLocalContinuousMultiplierCyclicMap(BaseFeatureMap):
    """
    Pure Local Continuous Multiplier Cyclic Map

    This feature map first reorders the 80-dimensional input using fixed PCA loadings computed offline, ensuring
    that the most informative features are grouped together. The reordered vector is then partitioned evenly among
    10 qubits over 8 cycles using a modulo-based round-robin assignment. In each cycle, each qubit is rotated with
    a gate that cycles among {Rz, Rx, Ry}. The rotation angle is given by a continuous multiplier determined via
the linear mapping:

        α_j = ((π - π/4) / (v_max - v_min)) * (μ_j - v_min) + π/4,

    where μ_j is the variance (computed over the features in that cycle), and v_min and v_max are offline determined
    parameters. The multiplier is optionally clipped to lie between π/4 and π. After the rotation layer, a dynamic
    entanglement layer is applied: if the aggregated variance in that cycle exceeds a fixed threshold τ (also set offline),
    a fully connected CNOT network is applied; otherwise, a star-type (hub-based) entanglement configuration is used.

    The overall unitary encoding is given by:
        U(x) =  ∏_{j=1}^{8} [ E_j · (⊗_{q=0}^{9} R_{a(j)}(α_j * x'_{10(j-1)+q+1}) ) ],
    where a(j) cycles through {Rz, Rx, Ry}.
    """

    def __init__(self,
                 n_qubits: int,
                 n_cycles: int = 8,
                 v_min: float = 0.01,
                 v_max: float = 0.1,
                 tau: float = 0.5,
                 hub_qubit: int = 0) -> None:
        """Initialize the Pure Local Continuous Multiplier Cyclic Map.

        Args:
            n_qubits (int): Number of qubits. For this feature map, n_qubits * n_cycles must equal 80 (typically, 10 qubits and 8 cycles).
            n_cycles (int, optional): Number of encoding cycles. Defaults to 8.
            v_min (float, optional): Lower bound for variance scaling (offline determined). Defaults to 0.01.
            v_max (float, optional): Upper bound for variance scaling (offline determined). Defaults to 0.1.
            tau (float, optional): Threshold for dynamic entanglement selection (offline calibrated). Defaults to 0.5.
            hub_qubit (int, optional): Designated hub qubit for star-type entanglement. Defaults to 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")
        self.v_min: float = v_min
        self.v_max: float = v_max
        self.tau: float = tau
        self.hub_qubit: int = hub_qubit

        # Fixed non-trainable reordering based on offline computed PCA loadings
        # Here, we use an example reordering: a simple cyclic shift
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 5)

        # Define rotation gates to cycle through for each cycle: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Pure Local Continuous Multiplier Cyclic Map.

        Process:
          1. Reorder the input vector using fixed PCA loadings.
          2. Partition the 80 features into n_cycles blocks, each of size n_qubits (10 features per cycle).
          3. For each cycle j (j = 0,...,n_cycles-1):
             a. Compute the variance μ_j of the cycle's features.
             b. Determine the continuous multiplier using the formula:
                α_j = ((π - π/4) / (v_max - v_min)) * (μ_j - v_min) + π/4,
                with optional clipping to ensure α_j ∈ [π/4, π].
             c. Select the rotation gate for the cycle by cycling through {RZ, RX, RY}.
             d. Apply the rotation gate on each qubit with angle = α_j * (feature value).
             e. Compute the aggregated variance for the cycle (sum of squared deviations) and, if it exceeds tau,
                apply a fully connected CNOT entanglement layer; otherwise, apply a star-type entanglement using the hub qubit.

        Args:
            x (np.ndarray): Input data sample with 80 features.
        """
        # Step 1: Reorder the input vector using fixed PCA loadings
        x_reordered: np.ndarray = x[self.reorder_indices]

        # Process each cycle
        for cycle in range(self.n_cycles):
            start_idx: int = cycle * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            cycle_features: np.ndarray = x_reordered[start_idx:end_idx]

            # Step 2a: Compute the variance (μ_j) for the cycle
            # Using sample variance (with population normalization)
            cycle_variance: float = np.var(cycle_features)

            # Step 2b: Determine the continuous multiplier α_j via linear mapping
            multiplier: float = ((np.pi - (np.pi / 4)) / (self.v_max - self.v_min)) * (cycle_variance - self.v_min) + (np.pi / 4)
            # Optional clipping to ensure multiplier is within [π/4, π]
            multiplier = np.clip(multiplier, a_min=np.pi / 4, a_max=np.pi)

            # Step 2c: Select the rotation gate for this cycle
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]

            # Step 2d: Apply the chosen rotation gate on each qubit with angle = multiplier * feature
            for q in range(self.n_qubits):
                angle = multiplier * cycle_features[q]
                rotation_gate(phi=angle, wires=[q])

            # Step 2e: Dynamic entanglement layer
            # Compute aggregated variance as the sum of squared deviations: equivalent to n_qubits * cycle_variance
            aggregated_variance: float = self.n_qubits * cycle_variance
            if aggregated_variance > self.tau:
                # Fully connected entanglement: apply CNOT between every distinct pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type entanglement: apply CNOTs with the designated hub qubit
                for target in range(self.n_qubits):
                    if target != self.hub_qubit:
                        qml.CNOT(wires=[self.hub_qubit, target])
        # End of feature map circuit
