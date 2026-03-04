import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class SeedFeatureMap(BaseFeatureMap):
    """Streamlined Hierarchical Entanglement Map Feature Map.

    This feature map implements the following circuit structure for an input of dimension 8*n_qubits (e.g., 80 for 10 qubits):
    
    |Φ(x)⟩ = (∏_{l=1}^{4} [ U_strong^(l) · U_moderate^(l) · U_local^(l) · R_l ]) · U_perm · (∏_{l=5}^{8} [ U_strong^(l) · U_moderate^(l) · U_local^(l) · R_l ]) |0⟩^⊗n
    
    Each layer l applies:
      - U_strong^(l): Global entanglement via CZ gates on qubit pairs with strong correlations (Corr ≥ τ_high).
      - U_moderate^(l): Global entanglement via CZ gates on qubit pairs with moderate correlations (τ_low ≤ Corr < τ_high).
      - U_local^(l): A local entanglement block implemented as a ring of CNOT gates linking adjacent qubits.
      - R_l: A triple rotation sequence on each qubit, where for each qubit j the rotations are applied in the order:
               RX(γ · x[8·j + l]), RY(δ · x[8·j + l]), RZ(η · x[8·j + l]).
    A single mid-circuit permutation block U_perm is applied between the fourth and fifth layers (implemented via reversing the qubit order).

    Note: Although designed to be independent of the number of qubits, this implementation is intended for a 10-qubit simulator (80-dimensional input).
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
        """Initialize the Streamlined Hierarchical Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (for 80-dimensional input, n_qubits should be 10).
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            eta (float): Scaling factor for RZ rotations.
            tau_high (float): Threshold for strong entanglement (for CZ gates connecting strongly correlated qubits).
            tau_low (float): Threshold for moderate entanglement (for CZ gates connecting moderately correlated qubits).
            layers (int): Total number of re-uploading layers (default is 8).
            corr_matrix (Optional[np.ndarray]): An optional full correlation matrix of shape (n_qubits, n_qubits).
                If provided, qubit pairs (i,j) with corr_matrix[i,j] ≥ tau_high are deemed strongly correlated and those with
                tau_low ≤ corr_matrix[i,j] < tau_high are deemed moderately correlated. If None, all pairs are treated as strongly correlated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.eta: float = eta
        self.tau_high: float = tau_high
        self.tau_low: float = tau_low
        self.layers: int = layers

        # Precompute the qubit pairs for the global entanglement sub-blocks
        if corr_matrix is None:
            # If no correlation matrix is provided, treat all distinct qubit pairs as strongly correlated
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
        """Construct the quantum circuit for the Streamlined Hierarchical Entanglement Map.

        The input x is expected to be a 1D NumPy array of length (n_qubits * layers), which corresponds to 8 features per qubit for 10 qubits.

        For layers 0 to 3, the circuit applies the sequence:
            U_strong -> U_moderate -> U_local -> R_l
        Then a mid-circuit permutation block U_perm is applied (implemented as a reversal of the qubit order),
        followed by layers 4 to 7 with the same structure.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers, ).
        """
        expected_features: int = self.n_qubits * self.layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input with {expected_features} features, but got {x.shape[0]}")

        # Initial mapping: identity mapping of qubit indices
        current_mapping: List[int] = list(range(self.n_qubits))

        # Iterate over each re-uploading layer
        for layer in range(self.layers):
            # Apply the mid-circuit permutation block between layer 4 and layer 5
            if layer == 4:
                # Permutation implemented as a simple reversal of the current qubit mapping
                current_mapping = current_mapping[::-1]

            # Global Entanglement Blocks
            # U_strong: Apply CZ gates for qubit pairs with strong correlations
            for (i, j) in self.strong_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])
            # U_moderate: Apply CZ gates for qubit pairs with moderate correlations
            for (i, j) in self.moderate_pairs:
                qml.CZ(wires=[current_mapping[i], current_mapping[j]])

            # Local Entanglement Block: Ring of CNOT gates connecting adjacent qubits
            for i in range(self.n_qubits):
                qml.CNOT(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])

            # Re-uploading: Apply a triple rotation sequence on each qubit
            for j in range(self.n_qubits):
                feature_index: int = 8 * j + layer
                # The rotation sequence is applied in the order: RX, then RY, then RZ
                qml.RX(phi=self.gamma * x[feature_index], wires=[current_mapping[j]])
                qml.RY(phi=self.delta * x[feature_index], wires=[current_mapping[j]])
                qml.RZ(phi=self.eta * x[feature_index], wires=[current_mapping[j]])
