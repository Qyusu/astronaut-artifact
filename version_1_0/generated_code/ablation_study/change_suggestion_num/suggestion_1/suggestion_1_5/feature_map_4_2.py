import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Sparse Global Coupling RY Feature Map

    This feature map encodes an 80-dimensional input (PCA-reduced) by splitting it into 8 groups of 10 features each.
    For each group, every feature is encoded by an RY rotation with angle π * x, mapping the classical information onto
    the quantum state. Intra-group (local) entanglement is achieved with a cyclic (ring) of CZ gates acting on the
    10 qubits. In a subsequent sparse global coupling layer, non-adjacent group pairs are correlated via a
    controlled-phase (CP) gate. The CP phase is given by θ = π * ((ρ + 1) / 2), where ρ is the normalized Pearson
    correlation coefficient between the two groups. Only group pairs with |ρ| > τ (default threshold 0.3) are
    considered, ensuring that only statistically significant inter-group couplings are applied. 

    Note: Although the design is conceptually independent of the number of qubits, this implementation is intended
          for execution on a 10-qubit simulator.

    Hyperparameters:
      - n_qubits (int): Number of qubits (for this implementation, typically 10).
      - blocks (int): Number of groups to partition the 80 features (default: 8).
      - features_per_block (int): Number of features per group (default: 10).
      - tau (float): Threshold for the absolute Pearson correlation to trigger inter-group coupling (default: 0.3).
      - inter_group_offset (int): Offset used in pairing qubits for the inter-group controlled-phase coupling (default: 3).
    """

    def __init__(self, n_qubits: int, blocks: int = 8, features_per_block: int = 10, tau: float = 0.3, inter_group_offset: int = 3) -> None:
        """
        Initialize the Sparse Global Coupling RY Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 in this simulator).
            blocks (int, optional): Number of groups to partition the input features. Defaults to 8.
            features_per_block (int, optional): Number of features per group. Defaults to 10.
            tau (float, optional): Threshold for absolute Pearson correlation to trigger inter-group coupling. Defaults to 0.3.
            inter_group_offset (int, optional): Offset for pairing qubits in the inter-group coupling layer. Defaults to 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.blocks: int = blocks
        self.features_per_block: int = features_per_block
        self.tau: float = tau
        self.inter_group_offset: int = inter_group_offset

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Sparse Global Coupling RY Feature Map.

        The 80-dimensional input is divided into 8 groups of 10 features each. For each group:
          1. Each feature is encoded via an RY rotation on a qubit using an angle π * x_feature.
          2. A cyclic (ring-based) intra-group entanglement is applied using CZ gates (coupling each qubit to its neighbor
             with periodic boundary conditions).

        After processing all groups, a sparse global coupling layer is applied. For every non-adjacent pair of groups
        (i.e., groups separated by at least one group), the Pearson correlation coefficient is computed. If its absolute
        value exceeds the threshold tau, controlled-phase gates (CP) are applied between the qubits with a phase
        given by θ = π * ((ρ + 1) / 2), where ρ is the correlation coefficient.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim: int = self.blocks * self.features_per_block
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector must be {expected_dim}-dimensional.")

        # Process each group: encode features and apply intra-group cyclic CZ entanglement
        for g in range(self.blocks):
            start_idx: int = g * self.features_per_block

            # Encode each feature in the group with an RY rotation
            for i in range(self.features_per_block):
                angle: float = np.pi * x[start_idx + i]
                qml.RY(phi=angle, wires=[i])

            # Apply intra-group cyclic (ring) entanglement using CZ gates
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

        # Sparse inter-group coupling: apply controlled-phase (CP) gates based on Pearson correlation
        # Only consider non-adjacent group pairs (gap > 1) to ensure sparse global coupling
        for g in range(self.blocks):
            group_g: np.ndarray = x[g * self.features_per_block : (g + 1) * self.features_per_block]
            for g_prime in range(g + 2, self.blocks):
                group_gp: np.ndarray = x[g_prime * self.features_per_block : (g_prime + 1) * self.features_per_block]
                # Compute the Pearson correlation coefficient between the two groups
                corr_matrix: np.ndarray = np.corrcoef(group_g, group_gp)
                rho: float = corr_matrix[0, 1]

                # Apply controlled-phase coupling only if the correlation strength exceeds the threshold
                if abs(rho) > self.tau:
                    # Remap the correlation from [-1, 1] to a phase in [0, π]
                    theta: float = np.pi * ((rho + 1) / 2)

                    # Apply the CP gate on each qubit with an offset different from the intra-group ring
                    for i in range(self.n_qubits):
                        target: int = (i + self.inter_group_offset) % self.n_qubits
                        qml.ControlledPhaseShift(phi=theta, wires=[i, target])

        return
