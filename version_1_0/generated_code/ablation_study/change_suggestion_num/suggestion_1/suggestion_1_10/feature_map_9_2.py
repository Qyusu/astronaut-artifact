import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Tiered Global Entanglement with Minimal Permutation Map Feature Map.

    This feature map partitions an 80-dimensional input (for 10 qubits) into 10 groups and re-uploads them sequentially over 8 layers.
    In the first 4 layers, a triple rotation sequence (RZ, RY and RX) is applied to each qubit followed by a local entanglement block
    (a ring of CNOT gates connecting adjacent qubits). A fixed, minimal mid-circuit permutation block (here implemented as a reversal
    of the qubit order) is applied between layers 4 and 5. In the final 4 layers, after the rotation and local entanglement blocks,
    a two-tiered global entanglement is introduced: a moderate entanglement tier (applying CZ gates to qubit pairs whose
    correlations lie between a lower (τ_low) and a higher (τ_high) threshold) and a strong entanglement tier (applying CZ gates for
    pairs meeting or exceeding τ_high). The rotation angles are computed as linear functions of the input features
    scaled by parameters gamma, delta and eta. The entanglement pairings are determined from a provided correlation matrix.
    If none is provided, all pairs are assumed to be strongly correlated.
    """

    def __init__(
        self,
        n_qubits: int,
        gamma: float = 1.0,
        delta: float = 1.0,
        eta: float = 1.0,
        tau_high: float = 0.7,
        tau_low: float = 0.4,
        layers: int = 8,
        corr_matrix: Optional[np.ndarray] = None
    ) -> None:
        """Initialize the Tiered Global Entanglement with Minimal Permutation Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            eta (float): Scaling factor for RZ rotations.
            tau_high (float): High threshold for strong correlations (for U_strong).
            tau_low (float): Low threshold for moderate correlations (for U_moderate).
            layers (int): Total number of layers (default is 8).
            corr_matrix (Optional[np.ndarray]): Precomputed correlation matrix of shape (n_qubits, n_qubits).
                If provided, qubit pairs (i, j) are classified as strong if corr_matrix[i, j] >= tau_high and as moderate if
                tau_low <= corr_matrix[i, j] < tau_high. If None, all pairs are considered strongly correlated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.eta: float = eta
        self.tau_high: float = tau_high
        self.tau_low: float = tau_low
        self.layers: int = layers

        # Precompute qubit pairs for the global entanglement blocks based on the correlation matrix
        if corr_matrix is None:
            # Default: consider all qubit pairs as strongly correlated
            self.strong_pairs: List[Tuple[int, int]] = [
                (i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)
            ]
            self.moderate_pairs: List[Tuple[int, int]] = []
        else:
            self.strong_pairs = []
            self.moderate_pairs = []
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    if corr_matrix[i, j] >= tau_high:
                        self.strong_pairs.append((i, j))
                    elif corr_matrix[i, j] >= tau_low:
                        self.moderate_pairs.append((i, j))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Tiered Global Entanglement with Minimal Permutation Map feature map.

        The 80-dimensional input is partitioned into 10 groups and uploaded over 8 layers. For layers 1-4 (0-indexed 0 to 3),
        each layer applies a triple rotation sequence (RZ, RY, RX) to each qubit followed by a local entanglement block implemented
        as a ring of CNOT gates linking adjacent qubits. A fixed mid-circuit permutation (implemented via a reversal of the
        qubit order) is then applied between layers 4 and 5. For layers 5-8 (0-indexed 4 to 7), after applying the rotation
        and local entanglement blocks, a tiered global entanglement block is applied using CZ gates in two tiers: first, moderate
        entanglement for pairs with correlations between τ_low and τ_high, and second, strong entanglement for pairs with correlations
        at or above τ_high.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,), expected to be 80-dimensional for 10 qubits.
        """
        expected_features: int = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input with {expected_features} features, but got {x.shape[0]}")

        # Initial qubit mapping (logical to physical) is the identity mapping
        current_mapping: List[int] = list(range(self.n_qubits))

        # Block 1: Layers 1 to 4 (0-indexed layers 0 to 3)
        for layer in range(0, 4):
            # Apply the rotation sequence for each qubit
            for j in range(self.n_qubits):
                feature_index: int = 8 * j + layer
                # According to the formula: RZ(η*x), then RY(δ*x), then RX(γ*x)
                qml.RZ(phi=self.eta * x[feature_index], wires=[current_mapping[j]])
                qml.RY(phi=self.delta * x[feature_index], wires=[current_mapping[j]])
                qml.RX(phi=self.gamma * x[feature_index], wires=[current_mapping[j]])

            # Local entanglement block: apply a ring of CNOT gates connecting each qubit to its neighbor
            for i in range(self.n_qubits):
                qml.CNOT(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])

        # Mid-circuit permutation block applied between layers 4 and 5
        # Minimal permutation: perform a fixed permutation by reversing the qubit order
        current_mapping = current_mapping[::-1]

        # Block 2: Layers 5 to 8 (0-indexed layers 4 to 7)
        for layer in range(4, 8):
            # Apply the rotation sequence for each qubit
            for j in range(self.n_qubits):
                feature_index: int = 8 * j + layer
                qml.RZ(phi=self.eta * x[feature_index], wires=[current_mapping[j]])
                qml.RY(phi=self.delta * x[feature_index], wires=[current_mapping[j]])
                qml.RX(phi=self.gamma * x[feature_index], wires=[current_mapping[j]])

            # Local entanglement block: ring of CNOT gates
            for i in range(self.n_qubits):
                qml.CNOT(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])

            # Global entanglement blocks for tiered correlations
            # Moderate entanglement tier: apply CZ gates for qubit pairs in the moderate correlation set
            for (i, j) in self.moderate_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])
            # Strong entanglement tier: apply CZ gates for qubit pairs in the strong correlation set
            for (i, j) in self.strong_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])
