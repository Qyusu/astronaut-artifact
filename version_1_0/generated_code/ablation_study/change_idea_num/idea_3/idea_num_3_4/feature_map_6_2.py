import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PreEntanglementHadamardOverlapMap(BaseFeatureMap):
    """Pre-Entanglement Hadamard Overlap Map feature map.

    This feature map first reorders the 80-dimensional pre-normalized PCA features using a fixed dual-objective
    permutation that considers explained variance and inter-feature correlations. The permuted features are then
    divided into four overlapping layers using a fixed offset δ (default: 5), creating a sliding-window effect.
    In each layer (ℓ = 0, 1, 2, 3) and for each qubit (i = 0, …, n_qubits-1), the following operations are applied:
      - An R_y rotation with angle 2π * x[π*((20ℓ + 2i + 1 + δ) mod 80)]
      - Followed by an R_z rotation with angle 2π * x[π*((20ℓ + 2i + 2 + δ) mod 80)]
    Immediately after these rotations, a global Hadamard transform (H^(⊗n_qubits)) is applied to all qubits to
    robustly mix the encoded information, and then a nearest-neighbor entanglement block is executed via CNOT
    gates connecting each qubit i to qubit (i+1) mod n_qubits.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4); the input feature vector is expected to have length 2 * n_qubits * n_layers (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
        offset (int): Constant offset δ to introduce overlapping segmentation (default: 5).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offset: int = 5) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.offset = offset
        self.total_features = 2 * self.n_qubits * self.n_layers  # Expected to be 80 for 10 qubits and 4 layers

        if base_permutation is None:
            # Generate a fixed dual-objective permutation for reproducibility
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Pre-Entanglement Hadamard Overlap Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")
        
        # Iterate over each layer
        for ell in range(self.n_layers):
            # For each qubit in the current layer, apply two-axis rotations with overlapping segmentation
            for i in range(self.n_qubits):
                # Compute indices with offset δ
                idx_ry = (20 * ell + 2 * i + 1 + self.offset) % self.total_features
                idx_rz = (20 * ell + 2 * i + 2 + self.offset) % self.total_features
                
                # Map indices through the fixed dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])
                
                # Compute rotation angles (scaled by 2π)
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]
                
                # Apply R_y rotation followed by R_z rotation on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply a global Hadamard transform on all qubits
            for q in range(self.n_qubits):
                qml.Hadamard(wires=[q])
            
            # Apply nearest-neighbor entanglement via CNOT gates (with wrap-around)
            for i in range(self.n_qubits):
                qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
