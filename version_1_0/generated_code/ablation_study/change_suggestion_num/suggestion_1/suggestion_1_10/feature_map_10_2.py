import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """Minimal Permutation Triple-Rotation Map with Tiered Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning it into 10 groups (one for each qubit) across 8 re-uploading layers. 
    The circuit structure is defined as follows:

        |Φ(x)⟩ = ( ∏_{l=1}^{4} [ U_local^(l) • R_l ] ) • U_perm • ( ∏_{l=5}^{8} [ U_strong^(l) • U_moderate^(l) • U_local^(l) • R_l ] ) |0⟩^(⊗10)

    where for each layer l (with l = 1, .., 8):
      - R_l = ⊗_{j=1}^{10} ( R_z(η · x_{8(j-1)+l}) • R_y(δ · x_{8(j-1)+l}) • R_x(γ · x_{8(j-1)+l}) ) is the triple rotation sequence applied on each qubit. 
      - U_local^(l) is a local entanglement block implemented as a ring of CNOT gates connecting adjacent qubits.
      - U_perm is a deterministic permutation block applied once at the beginning of layer 5 (implemented via a reversal of the qubit ordering).
      - U_strong^(l) and U_moderate^(l) are tiered global entanglement blocks applied only in layers 5 to 8. They use CZ gates to connect qubit pairs with strong and moderate correlations, 
        respectively, as determined by a precomputed correlation matrix.

    Note: Although the design is independent of the number of qubits, this implementation is executed on a 10-qubit simulator (with an 80-dimensional input).
    """

    def __init__(self,
                 n_qubits: int,
                 gamma: float = 1.0,
                 delta: float = 1.0,
                 eta: float = 1.0,
                 tau_high: float = 0.7,
                 tau_low: float = 0.4,
                 layers: int = 8,
                 corr_matrix: Optional[np.ndarray] = None) -> None:
        """Initialize the Minimal Permutation Triple-Rotation Map with Tiered Global Entanglement.
        
        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
            gamma (float): Scaling factor for RX rotations.
            delta (float): Scaling factor for RY rotations.
            eta (float): Scaling factor for RZ rotations.
            tau_high (float): Threshold for strong correlations (for U_strong global entanglement).
            tau_low (float): Threshold for moderate correlations (for U_moderate global entanglement).
            layers (int): Total number of re-uploading layers (default is 8).
            corr_matrix (np.ndarray, optional): Precomputed correlation matrix of shape (n_qubits, n_qubits).
                Qubit pairs with correlation ≥ tau_high are treated as strongly correlated, while pairs with correlation in [tau_low, tau_high) are moderately correlated.
                If not provided, all distinct qubit pairs are treated as strongly correlated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.delta: float = delta
        self.eta: float = eta
        self.tau_high: float = tau_high
        self.tau_low: float = tau_low
        self.layers: int = layers

        # Precompute qubit pairs for global entanglement blocks
        if corr_matrix is None:
            # If no correlation matrix is provided, treat all distinct pairs as strongly correlated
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
        """Construct the quantum circuit for the Minimal Permutation Triple-Rotation Map with Tiered Global Entanglement.
        
        The input x is expected to be a 1D NumPy array with 80 features (10 qubits × 8 layers). 
        For layers 1 to 4 (indices 0 to 3), the circuit applies a local entanglement block (ring of CNOTs) followed by the triple rotation sequence.
        A deterministic permutation block (implemented by reversing the qubit order) is applied once at the beginning of layer 5 (index 4).
        For layers 5 to 8 (indices 4 to 7), the circuit applies tiered global entanglement blocks (using CZ gates for strong and moderate correlations), 
        then a local entanglement block, and finally the triple rotation sequence.
        
        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * layers,) = (80,).
        """
        expected_features: int = self.n_qubits * self.layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input with {expected_features} features, but got {x.shape[0]}")

        # Initial mapping: logical qubit indices to physical wires
        current_mapping: List[int] = list(range(self.n_qubits))

        # Iterate over each re-uploading layer
        for layer in range(self.layers):
            # Apply the single deterministic permutation block at the beginning of layer 5 (i.e., at layer index 4)
            if layer == 4:
                # Minimal permutation: reverse the current qubit mapping
                current_mapping = current_mapping[::-1]

            if layer < 4:
                # Layers 1-4: Only local entanglement (ring of CNOT gates) is applied
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])
            else:
                # Layers 5-8: Apply tiered global entanglement followed by local entanglement
                # U_strong: Global entanglement using CZ gates for strongly correlated qubit pairs
                for (i, j) in self.strong_pairs:
                    qml.CZ(wires=[current_mapping[i], current_mapping[j]])
                # U_moderate: Global entanglement using CZ gates for moderately correlated qubit pairs
                for (i, j) in self.moderate_pairs:
                    qml.CZ(wires=[current_mapping[i], current_mapping[j]])
                # U_local: Local entanglement via a ring of CNOT gates
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[current_mapping[i], current_mapping[(i + 1) % self.n_qubits]])

            # Apply the triple rotation sequence R_l on each qubit
            # Feature index mapping: for qubit j, use the feature at index 8 * j + layer (0-indexed)
            for j in range(self.n_qubits):
                feature_index: int = 8 * j + layer
                # Apply rotations in the order: RZ, then RY, then RX
                qml.RZ(phi=self.eta * x[feature_index], wires=[current_mapping[j]])
                qml.RY(phi=self.delta * x[feature_index], wires=[current_mapping[j]])
                qml.RX(phi=self.gamma * x[feature_index], wires=[current_mapping[j]])
