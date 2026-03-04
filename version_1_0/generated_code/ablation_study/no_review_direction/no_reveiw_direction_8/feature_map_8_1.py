import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridSoftGlobalPreencodingWithTunableScalingAndSoftEntanglementBlending(BaseFeatureMap):
    """
    Hybrid Soft Global Pre-encoding with Tunable Scaling and Soft Entanglement Blending

    This feature map implements a two-stage encoding:
      1. Global Pre-encoding:
         Each qubit is rotated about the z-axis with an angle computed as:
            angle_q = γ * (sum_{i=0}^{79} w[q, i] * x[i])
         where the weights w are fixed from PCA loadings (stored as a circulant matrix) and
         the global scaling factor γ is determined by a linear mapping from a robust global
         statistic G (computed from x) to the range [π/16, π/4]:
            γ = ((π/4 - π/16) / (G_max - G_min)) * (G - G_min) + π/16
         In this implementation, G is chosen as the variance of the input x.

      2. Local Encoding and Soft Entanglement Blending:
         (a) The 80-dimensional input is non-trainably reordered (to group informative features)
             and min–max normalized to [-1, 1].
         (b) The resulting vector is partitioned over a number of cycles (default 8 cycles), with
             each cycle handling n_qubits features (n_qubits * n_cycles must equal 80).
         (c) In each cycle j:
             - A local rotation scaling factor α_j is computed from the cycle's variance μ_j via:
               α_j = ((π - π/4) / (v_max - v_min)) * (μ_j - v_min) + π/4, clipped to [π/4, π].
             - A rotation gate is chosen in a cyclic order from {RZ, RX, RY} and applied to each qubit
               with angle = α_j * (feature value).
             - A blending parameter β_j is computed as:
               β_j = clamp((μ_j - T_min) / (T_max - T_min), 0, 1)
             - For entanglement, a star-type configuration is always applied (using a designated hub qubit),
               and additional controlled Z rotations (CRZ) are applied on extra qubit pairs with an angle
               proportional to β_j. In effect, the extra entanglement gradually blends the star-type
               unitary into a fully connected entanglement unitary.

    Overall, the unitary is given by:
      U(x) = U_pre(x)  ∏_{j=1}^{n_cycles} [ U_ent^(j) · U_rot^(j)(x') ],
    where U_pre(x) is the global pre-encoding and U_ent^(j) is the blended entanglement layer in the j-th cycle.
    """

    def __init__(self,
                 n_qubits: int,
                 n_cycles: int = 8,
                 G_min: float = 0.005,
                 G_max: float = 0.09,
                 v_min: float = 0.01,
                 v_max: float = 0.1,
                 T_min: float = 0.005,
                 T_max: float = 0.09,
                 hub_qubit: int = 0) -> None:
        """Initialize the Hybrid Soft Global Pre-encoding with Tunable Scaling and Soft Entanglement Blending feature map.

        Args:
            n_qubits (int): Number of qubits per cycle. (n_qubits * n_cycles must equal 80.)
            n_cycles (int, optional): Number of cycles to partition the 80 features. Defaults to 8.
            G_min (float, optional): Lower robust bound for global statistic G. Defaults to 0.005.
            G_max (float, optional): Upper robust bound for global statistic G. Defaults to 0.09.
            v_min (float, optional): Lower bound for local variance scaling. Defaults to 0.01.
            v_max (float, optional): Upper bound for local variance scaling. Defaults to 0.1.
            T_min (float, optional): Lower threshold for entanglement blending. Defaults to 0.005.
            T_max (float, optional): Upper threshold for entanglement blending. Defaults to 0.09.
            hub_qubit (int, optional): Designated hub qubit for star-type entanglement. Defaults to 0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        if self.n_qubits * self.n_cycles != 80:
            raise ValueError(f"Invalid configuration: n_qubits ({self.n_qubits}) * n_cycles ({self.n_cycles}) must equal 80.")
        
        # Global pre-encoding parameters
        self.G_min: float = G_min
        self.G_max: float = G_max

        # Local rotation scaling parameters
        self.v_min: float = v_min
        self.v_max: float = v_max

        # Entanglement blending thresholds
        self.T_min: float = T_min
        self.T_max: float = T_max

        # Designated hub qubit for star-type entanglement
        self.hub_qubit: int = hub_qubit

        # Fixed global weights: generate a circulant matrix based on PCA loadings (computed offline)
        base_vector = np.linspace(0.1, 1.0, 80)
        self.global_weights: np.ndarray = np.array([
            np.roll(base_vector, shift) for shift in range(self.n_qubits)
        ])

        # Fixed non-trainable reordering indices (example: cyclic shift) for grouping informative features
        self.reorder_indices: np.ndarray = np.roll(np.arange(80), 5)

        # Define rotation gates to cycle through for local encoding: RZ, RX, RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

        # Precompute extra entanglement pairs (those not included in the star-type entanglement)
        # Star-type connects hub_qubit to all other qubits.
        # Extra pairs are all unique pairs among qubits excluding the hub.
        self.extra_pairs = []
        for i in range(self.n_qubits):
            if i == self.hub_qubit:
                continue
            for j in range(i + 1, self.n_qubits):
                if j == self.hub_qubit:
                    continue
                self.extra_pairs.append((i, j))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Soft Global Pre-encoding with Tunable Scaling and Soft Entanglement Blending feature map.

        This method performs the following steps:
          1. Global Pre-encoding:
             - Compute a robust global statistic G from the input x (using variance here).
             - Map G to a scaling factor γ in the range [π/16, π/4].
             - For each qubit, apply an RZ rotation with angle = γ * (weighted sum of all 80 features).

          2. Local Encoding and Entanglement Blending:
             - Reorder the input x via fixed PCA loadings and normalize it to [-1,1].
             - Partition the 80 features into n_cycles blocks (each of size n_qubits).
             - For each cycle j:
                a. Compute the cycle variance μ_j from the block.
                b. Map μ_j to a local rotation scaling factor α_j in the range [π/4, π].
                c. Select a rotation gate (cycling over RZ, RX, RY) and apply it on each qubit with angle = α_j * (feature value).
                d. Compute a blending parameter β_j = clamp((μ_j - T_min) / (T_max - T_min), 0, 1).
                e. Apply a star-type entanglement layer (CNOTs from the hub to all other qubits).
                f. For each extra entanglement pair, apply a CRZ gate with angle = β_j * π to smoothly blend in full connectivity.

        Args:
            x (np.ndarray): Input data sample with 80 features, each originally in [0,1].
        """
        # ----- Global Pre-Encoding -----
        # Compute robust global statistic G (using variance as a simple robust measure)
        G: float = np.var(x)
        # Map G to a global scaling factor γ in the range [π/16, π/4]
        gamma: float = ((np.pi/4 - np.pi/16) / (self.G_max - self.G_min)) * (G - self.G_min) + np.pi/16
        
        # For each qubit, compute the weighted sum of all features and apply an RZ rotation
        for q in range(self.n_qubits):
            angle_global: float = gamma * np.dot(self.global_weights[q], x)
            qml.RZ(phi=angle_global, wires=[q])
        
        # ----- Local Encoding -----
        # Reorder x using fixed PCA-based indices and normalize to [-1,1]
        x_reordered: np.ndarray = x[self.reorder_indices]
        x_local: np.ndarray = 2 * x_reordered - 1
        
        # Process each cycle
        for cycle in range(self.n_cycles):
            start_idx: int = cycle * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            cycle_features: np.ndarray = x_local[start_idx:end_idx]
            
            # Compute cycle variance μ_j (as a measure of local feature dispersion)
            mu_j: float = np.var(cycle_features)
            
            # Map μ_j to a local rotation scaling factor α_j in the range [π/4, π]
            alpha_j: float = ((np.pi - (np.pi/4)) / (self.v_max - self.v_min)) * (mu_j - self.v_min) + (np.pi/4)
            alpha_j = np.clip(alpha_j, a_min=(np.pi/4), a_max=np.pi)
            
            # Select the rotation gate for this cycle in cyclic order: RZ, RX, RY
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            
            # Apply the selected rotation to each qubit with angle scaled by the feature value
            for q in range(self.n_qubits):
                angle_local: float = alpha_j * cycle_features[q]
                rotation_gate(phi=angle_local, wires=[q])
            
            # ----- Soft Entanglement Blending -----
            # Compute the blending parameter β_j using cycle variance and thresholds T_min and T_max
            beta_j: float = np.clip((mu_j - self.T_min) / (self.T_max - self.T_min), 0.0, 1.0)
            
            # First, apply star-type entanglement: connect the hub qubit to every other qubit
            for target in range(self.n_qubits):
                if target != self.hub_qubit:
                    qml.CNOT(wires=[self.hub_qubit, target])
            
            # Then, for each extra pair (those not involving the hub), apply a CRZ gate with angle scaled by beta_j
            for (i, j) in self.extra_pairs:
                qml.CRZ(phi=beta_j * np.pi, wires=[i, j])
        # End of feature map circuit
