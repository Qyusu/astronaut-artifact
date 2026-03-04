import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SingleHadamardPostEntanglementMinimalistMap(BaseFeatureMap):
    """Single Hadamard Post-Entanglement Minimalist Map feature map.

    This feature map reorders the 80-dimensional pre-normalized PCA features using a fixed dual-objective
    permutation (π*) that is optimized to balance explained variance and inter-feature correlations. The
    permuted features are partitioned into four layers, each with its own adjustable overlap offset δₗ (optimized
    offline, defaulting to 5 for each layer). Within each layer, for every qubit i (i = 0,...,9), the encoding
    is achieved by applying an R_z rotation with angle 2π · x[π*((20ℓ + 2i + 2 + δₗ) mod 80)] followed by an R_y
    rotation with angle 2π · x[π*((20ℓ + 2i + 1 + δₗ) mod 80)], thus ensuring a strictly linear, non-trainable
    mapping of the input features. A hardware-efficient nearest-neighbor entanglement operator (implemented via
    cyclic CNOT gates) then fuses local correlations. Finally, after all layers have been processed, a single global
    Hadamard transform (H^(⊗10)) is applied to the state to induce robust long-range mixing.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector should have length 2*n_qubits*n_layers
                        (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): A list or array of length n_layers specifying the layer-specific overlap offsets δₗ.
                                      If None, defaults to [5, 5, 5, 5].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offsets: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * n_qubits * n_layers  # Expected to be 80 for 10 qubits and 4 layers

        if offsets is None:
            self.offsets = [5] * n_layers
        else:
            offsets = np.array(offsets)
            if offsets.shape[0] != n_layers:
                raise ValueError(f"Offsets must be of length {n_layers}.")
            self.offsets = offsets

        if base_permutation is None:
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Single Hadamard Post-Entanglement Minimalist Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to the [0, 1] range.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            delta = self.offsets[ell]
            block_start = 20 * ell  # Each layer nominally uses 20 features
            for i in range(self.n_qubits):
                # Compute indices for rotations with the layer-specific offset
                # R_z rotation index corresponds to: (20*ell + 2*i + 2 + δₗ) mod total_features
                # R_y rotation index corresponds to: (20*ell + 2*i + 1 + δₗ) mod total_features
                idx_rz = (block_start + 2 * i + 2 + delta) % self.total_features
                idx_ry = (block_start + 2 * i + 1 + delta) % self.total_features

                # Map indices through the fixed dual-objective permutation π*
                feature_idx_rz = int(self.dual_permutation[idx_rz])
                feature_idx_ry = int(self.dual_permutation[idx_ry])

                # Compute rotation angles (scaled by 2π)
                angle_rz = 2 * np.pi * x[feature_idx_rz]
                angle_ry = 2 * np.pi * x[feature_idx_ry]

                # Apply R_z rotation followed by R_y rotation on qubit i
                qml.RZ(phi=angle_rz, wires=[i])
                qml.RY(phi=angle_ry, wires=[i])
            
            # Apply nearest-neighbor entanglement (cyclic CNOTs) for the current layer
            for i in range(self.n_qubits):
                qml.CNOT(wires=[i, (i + 1) % self.n_qubits])

        # After processing all layers, apply a single global Hadamard transform to all qubits
        for i in range(self.n_qubits):
            qml.Hadamard(wires=[i])
