import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridGlobalLocalMapWithVarianceTailoredMultipliersAndMADBasedEntanglement(BaseFeatureMap):
    """
    Hybrid Global-Local Map with Variance-Tailored Multipliers & MAD-Based Entanglement

    This feature map applies a two-stage encoding procedure. First, an offline normalization transforms the 80-dimensional
    input using fixed mean and standard deviation (computed offline). In the global pre-encoding stage, each qubit q
    receives an Rz rotation with angle = (π/4) * ∑₍i=0₎⁷⁹ w[q,i] * x̃ᵢ, where x̃ is the normalized input and the
    weight matrix w is constructed as a fixed circulant matrix based on PCA loadings.

    Next, the normalized input is reordered based on fixed PCA-determined importance metrics, and then evenly partitioned
    into 8 cycles (with 10 features per cycle for a 10-qubit system) using a round-robin assignment. Within each cycle j,
    a local rotation is applied on each qubit. The rotation gate is selected cyclically from {Rz, Rx, Ry}, and the rotation
    angle is computed as αⱼ times the assigned feature value. The multiplier αⱼ is chosen from a high set (e.g., {π, 3π/4, 2π/3})
    if the variance of the cycle exceeds a robust threshold τₘ, and from a low set (e.g., {π/4, π/2, π/3}) otherwise.

    Finally, an entanglement layer is added: if the median absolute deviation (MAD) of the cycle features exceeds a threshold τₑ,
    a fully connected CNOT network is applied; otherwise, a star-type entanglement centered on a designated hub qubit is used.

    The overall unitary is given by:
      U(x) = U_pre(x) ∏₍j=1₎⁸ (E_j · U_rot^(j)(x'))
    where U_pre(x) is the global pre-encoding and U_rot^(j)(x') is the local rotation in cycle j.
    """

    def __init__(self, n_qubits: int, n_cycles: int = 8, tau_m: float = 0.1, tau_e: float = 0.1, hub_qubit: int = 0) -> None:
        """Initialize the Hybrid Global-Local Map with Variance-Tailored Multipliers & MAD-Based Entanglement.

        Args:
            n_qubits (int): Number of qubits. For a complete feature map, n_qubits * n_cycles must equal 80 (e.g., 10 qubits and 8 cycles).
            n_cycles (int, optional): Number of cycles to partition the 80 features. Default is 8.
            tau_m (float, optional): Threshold for multiplier selection based on feature variance. Default is 0.1.
            tau_e (float, optional): Threshold for entanglement configuration based on MAD. Default is 0.1.
            hub_qubit (int, optional): Designated hub qubit for star-type entanglement. Default is 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")
        self.tau_m: float = tau_m
        self.tau_e: float = tau_e
        self.hub_qubit: int = hub_qubit

        # Offline normalization parameters (fixed statistics computed on a training dataset).
        # For demonstration, we use example values. In practice, these should be computed from training data.
        self.mu: np.ndarray = np.full(80, 0.5)    # Mean values for the 80 features
        self.sigma: np.ndarray = np.full(80, 0.2)   # Standard deviations for the 80 features

        # Global weights matrix for pre-encoding derived from a fixed circulant matrix based on PCA loadings.
        # Create a base weight vector (e.g., representing PCA loadings) and generate shifted versions for each qubit.
        self.base_weights: np.ndarray = np.linspace(0.1, 1, 80)
        self.global_weights: np.ndarray = np.zeros((self.n_qubits, 80))
        shift: int = 80 // self.n_qubits  # For instance, 80/10 = 8
        for q in range(self.n_qubits):
            self.global_weights[q, :] = np.roll(self.base_weights, q * shift)

        # Define a fixed reordering of the 80 features based on PCA-determined importance metrics (non-trainable).
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 5)  # Example fixed reordering

        # Define rotation gates for the local cycles, cycling among Rz, Rx, and Ry.
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

        # Define multiplier sets for local rotations.
        # High multipliers are used if the cycle's variance exceeds tau_m, otherwise low multipliers are used.
        self.high_multipliers = [np.pi, 3 * np.pi / 4, 2 * np.pi / 3]
        self.low_multipliers = [np.pi / 4, np.pi / 2, np.pi / 3]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Global-Local feature map with variance-tailored multipliers and MAD-based entanglement.

        The circuit is constructed in the following stages:
          1. Offline normalization: x̃ = (x - μ) / σ
          2. Global pre-encoding: Each qubit q is rotated by Rz with angle = (π/4) * ∑₍i₌₀₎⁷⁹ (w[q,i] * x̃ᵢ)
          3. Fixed reordering: The normalized vector is reordered according to fixed PCA loadings.
          4. Local cyclic encoding: For each cycle j (with 10 features):
              a. A local rotation is applied on each qubit using a rotation gate (cycling among Rz, Rx, Ry) with angle = αⱼ * feature
              b. The multiplier αⱼ is chosen based on the cycle's variance: high multipliers if variance > tau_m, low otherwise.
              c. An entanglement layer is then applied: fully connected CNOTs if the MAD exceeds tau_e, otherwise star-type entanglement.

        Args:
            x (np.ndarray): Input data sample with 80 features (after PCA reduction).
        """
        # Step 1: Offline normalization
        x_tilde: np.ndarray = (x - self.mu) / self.sigma

        # Step 2: Global pre-encoding using a fixed circulant weight matrix
        for q in range(self.n_qubits):
            # Compute weighted sum for qubit q
            weighted_sum = np.sum(self.global_weights[q, :] * x_tilde)
            angle_global = (np.pi / 4) * weighted_sum
            qml.RZ(phi=angle_global, wires=[q])

        # Step 3: Reorder the normalized input based on fixed PCA importance metrics
        x_reordered: np.ndarray = x_tilde[self.reorder_indices]

        # Step 4: Local cyclic encoding over n_cycles (8 cycles for 80 features)
        for cycle in range(self.n_cycles):
            start_idx = cycle * self.n_qubits
            end_idx = start_idx + self.n_qubits
            cycle_features = x_reordered[start_idx:end_idx]

            # Determine the multiplier for local rotations based on the variance of the cycle's features
            cycle_variance: float = np.var(cycle_features)
            if cycle_variance > self.tau_m:
                multiplier_set = self.high_multipliers
            else:
                multiplier_set = self.low_multipliers
            multiplier = multiplier_set[cycle % len(multiplier_set)]

            # Select local rotation gate for this cycle (cycling among Rz, Rx, and Ry)
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]

            # Apply local rotations on each qubit within the cycle
            for q in range(self.n_qubits):
                angle_local = multiplier * cycle_features[q]
                rotation_gate(phi=angle_local, wires=[q])

            # Determine entanglement configuration based on the MAD (median absolute deviation) of cycle features
            median_val = np.median(cycle_features)
            cycle_mad = np.median(np.abs(cycle_features - median_val))

            if cycle_mad > self.tau_e:
                # Fully connected entanglement: apply CNOT between every distinct pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type entanglement: apply CNOTs using the designated hub qubit
                for target in range(self.n_qubits):
                    if target != self.hub_qubit:
                        qml.CNOT(wires=[self.hub_qubit, target])

        # End of feature map construction
