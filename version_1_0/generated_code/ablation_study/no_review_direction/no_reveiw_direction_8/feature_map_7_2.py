import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridSoftGlobalPreencodingWithContinuousLocalEncoding(BaseFeatureMap):
    """
    Hybrid Soft Global Pre-encoding with Continuous Local Encoding

    This feature map performs a two-step encoding:
      1. Global pre-encoding: Each qubit is rotated using an Rz gate with an angle computed as (π/8)
         times the weighted sum of all 80 features. The weights are fixed and drawn from a circulant
         matrix derived from offline PCA loadings. This step captures overarching global correlations.
      2. Local encoding: The input data is then non-trainably reordered (using fixed PCA loadings) and
         min–max normalized to [-1, 1]. The 80 features are evenly partitioned over a specified number of
         cycles (default 8 cycles on 10 qubits, i.e. 10 features per cycle) via a modulo-based round-robin
         scheme. In each cycle, a cyclic rotation gate (cycling through Rz, Rx, and Ry) is applied to each
         qubit. The rotation angle is scaled by a multiplier computed via a linear mapping from the cycle’s
         average variance, according to:

           α_j = ((π - (π/4))/(v_max - v_min)) * (μ_j - v_min) + (π/4),

         where μ_j is the variance in the cycle and v_min, v_max are offline-determined parameters.
         Furthermore, a dynamic entanglement layer is applied: if the aggregate standard deviation (the sum
         over the 10 features) exceeds a threshold τ, a fully-connected CNOT network is used; otherwise, a
         star-type entanglement (using a designated hub qubit) is applied.

    Overall, the unitary applied is:
      U(x) = U_pre(x) * ∏_{j=1}^{8} [ E_j · U_rot^(j)(x') ],
    where U_pre(x) is the global pre-encoding and U_rot^(j)(x') represents the local encoding operation
    for cycle j.
    """

    def __init__(self,
                 n_qubits: int,
                 n_cycles: int = 8,
                 v_min: float = 0.01,
                 v_max: float = 0.1,
                 tau: float = 0.5,
                 hub_qubit: int = 0) -> None:
        """Initialize the Hybrid Soft Global Pre-encoding with Continuous Local Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For this design, n_qubits * n_cycles must equal 80.
            n_cycles (int, optional): Number of cycles to distribute the features. Defaults to 8.
            v_min (float, optional): Lower bound for variance scaling (offline determined). Defaults to 0.01.
            v_max (float, optional): Upper bound for variance scaling (offline determined). Defaults to 0.1.
            tau (float, optional): Threshold for dynamic entanglement selection. Defaults to 0.5.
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

        # Fixed global weights based on a circulant matrix using PCA loadings (computed offline)
        # Create a base vector (fixed) and then generate a circulant matrix; take first n_qubits rows.
        base_vector = np.linspace(0.1, 1.0, 80)
        self.global_weights: np.ndarray = np.array([
            np.roll(base_vector, shift) for shift in range(self.n_qubits)
        ])

        # Fixed non-trainable reordering based on offline computed PCA loadings
        # Here, a simple cyclic shift is used as an example
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 5)

        # Define rotation gates to cycle through for local encoding: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Soft Global Pre-encoding with Continuous Local Encoding.

        Process:
          1. Global pre-encoding:
             For each qubit q, compute an angle = (π/8) multiplied by the weighted sum over all 80 features,
             where the weights are fixed from a circulant matrix. Apply RZ rotations on each qubit accordingly.

          2. Local encoding:
             a. Reorder the input x using fixed PCA loadings and min–max normalize to [-1, 1].
             b. Evenly partition the 80 features into n_cycles blocks (each of size n_qubits).
             c. For each cycle j:
                i. Compute the cycle variance μ_j using np.var() on the block of features.
               ii. Calculate the rotation multiplier α_j using the linear mapping:
                      α_j = ((π - (π/4))/(v_max - v_min)) * (μ_j - v_min) + (π/4),
                   with clipping to ensure α_j remains within [π/4, π].
              iii. Choose a rotation gate from {RZ, RX, RY} in cyclic order (based on the cycle index).
               iv. Apply the chosen rotation on each qubit with angle = α_j * (feature value).
                v. Compute the aggregate measure as the sum of standard deviations of the features (approximated by
                   n_qubits * np.std()). If this aggregate exceeds tau, apply a fully connected CNOT network;
                   otherwise, deploy a star-type entanglement configuration using the designated hub qubit.

        Args:
            x (np.ndarray): Input data sample with 80 features, each originally in [0, 1].
        """
        # Step 1: Global Pre-encoding
        # For each qubit, apply an RZ rotation with angle = (π/8) * (weighted sum of all features)
        for q in range(self.n_qubits):
            angle_global = (np.pi / 8) * np.dot(self.global_weights[q], x)
            qml.RZ(phi=angle_global, wires=[q])

        # Step 2: Local encoding preprocessing
        # Reorder the input vector according to fixed PCA loadings and min–max normalize to [-1, 1]
        x_reordered: np.ndarray = x[self.reorder_indices]
        x_local: np.ndarray = 2 * x_reordered - 1

        # Process each cycle
        for cycle in range(self.n_cycles):
            start_idx: int = cycle * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            cycle_features: np.ndarray = x_local[start_idx:end_idx]

            # Step 2a: Compute the average variance μ_j for the cycle
            mu_j: float = np.var(cycle_features)

            # Step 2b: Determine the continuous rotation multiplier α_j via linear mapping
            alpha_j: float = ((np.pi - (np.pi / 4)) / (self.v_max - self.v_min)) * (mu_j - self.v_min) + (np.pi / 4)
            alpha_j = np.clip(alpha_j, a_min=np.pi / 4, a_max=np.pi)

            # Step 2c: Select the rotation gate for this cycle (cycling through RZ, RX, RY)
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]

            # Step 2d: Apply the selected rotation on each qubit with angle scaled by α_j
            for q in range(self.n_qubits):
                angle_local: float = alpha_j * cycle_features[q]
                rotation_gate(phi=angle_local, wires=[q])

            # Step 2e: Dynamic entanglement layer
            # Compute an aggregated measure as the sum of the standard deviations of the cycle's features
            aggregated_std: float = self.n_qubits * np.std(cycle_features)
            if aggregated_std > self.tau:
                # Fully connected entanglement: apply CNOT between every distinct pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type entanglement: use the designated hub qubit
                for target in range(self.n_qubits):
                    if target != self.hub_qubit:
                        qml.CNOT(wires=[self.hub_qubit, target])
        # End of feature map circuit
