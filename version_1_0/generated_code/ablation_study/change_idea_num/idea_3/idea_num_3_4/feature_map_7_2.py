import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridEntanglementOverlapMap(BaseFeatureMap):
    """Hybrid Entanglement Overlap Map feature map.

    This feature map reorders the 80 pre-normalized PCA features using a fixed dual-objective permutation π* that
    prioritizes both explained variance and inter-feature correlations. The permuted features are then divided into
    four overlapping layers using a fixed offset δ (default: 5) to create a sliding window effect that enhances
    feature interactions. For each layer ℓ (ℓ = 0, 1, 2, 3) and for each qubit i (i = 0, …, n_qubits-1), the circuit
    applies an R_y rotation with angle 2π · x[π*((20ℓ + 2i + 1 + δ) mod 80)] followed by an R_z rotation with angle 2π · x[π*((20ℓ + 2i + 2 + δ) mod 80)].
    After the rotations in each layer, a hybrid entanglement operator U_hybrid is applied which connects qubits via both
    nearest-neighbor and next-nearest-neighbor CNOT gates. Finally, a global Hadamard transform (H^(⊗n_qubits)) is
    applied to mix the state, promoting long-range feature integration.

    The overall circuit implemented is:
      |Φ(x)⟩ = ∏ₗ₌₀³ [ H^(⊗n_qubits) · U_hybrid · ( ⨂₍i=0₎^(n_qubits-1) R_z(2π · x_{π*((20ℓ+2i+2+δ) mod 80)})
                                                     R_y(2π · x_{π*((20ℓ+2i+1+δ) mod 80)}) ) ] |0⟩^(⊗n_qubits)

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector is expected to be of length 2 * n_qubits * n_layers (80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
        offset (int): The constant offset δ to introduce overlapping segmentation (default: 5).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offset: int = 5) -> None:
        """Initialize the Hybrid Entanglement Overlap Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D numpy array of length 80 representing the fixed dual-objective permutation π*.
            offset (int): Constant offset δ for overlapping segmentation (default: 5).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.offset = offset
        self.total_features = 2 * self.n_qubits * self.n_layers  # Expected to be 80

        if base_permutation is None:
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Entanglement Overlap Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values pre-normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            # For each qubit in the current layer, apply R_y and R_z rotations with overlapping segmentation
            for i in range(self.n_qubits):
                idx_ry = (20 * ell + 2 * i + 1 + self.offset) % self.total_features
                idx_rz = (20 * ell + 2 * i + 2 + self.offset) % self.total_features

                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Hybrid entanglement operator U_hybrid
            # Nearest-neighbor entanglement: connect each qubit to its immediate neighbor (with wrap-around)
            for i in range(self.n_qubits):
                target_nn = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target_nn])
            
            # Next-nearest-neighbor entanglement: connect each qubit to the qubit two positions ahead
            for i in range(self.n_qubits):
                target_nnn = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, target_nnn])
            
            # Apply a global Hadamard transform over all qubits
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
