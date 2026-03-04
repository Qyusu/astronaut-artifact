import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayerOptimizedOverlapGlobalQFTMap(BaseFeatureMap):
    """Layer-Optimized Overlap Global QFT Map feature map.

    This feature map reorders the 80-dimensional pre-normalized PCA features using a fixed dual-objective permutation (π*)
    that balances explained variance and inter-feature correlations. The permuted features are partitioned into four layers, each
    receiving a layer-specific overlap offset δₗ (optimized offline, defaulted to 5 for each layer). For each layer ℓ and for
    each qubit i, an R_y rotation with angle 2π·x[π*((20ℓ + 2i + 1 + δₗ) mod 80)] is applied, followed by an R_z rotation with
    angle 2π·x[π*((20ℓ + 2i + 2 + δₗ) mod 80)]. After processing the rotations for that layer, a standard nearest-neighbor
    entanglement operator is applied using cyclic CNOT gates, capturing short-range correlations. Once all layers are processed,
    a shallow Quantum Fourier Transform (QFT) is applied to the entire qubit register to achieve global mixing in a hardware-
    efficient manner.

    The overall circuit is given by:
      |Φ(x)⟩ = U_QFT [ ∏ₗ₌₀³ ( U_nn^(ℓ) ( ⨂_{i=0}^{9} ( R_y(2π·x_{π*((20ℓ+2i+1+δₗ) mod 80)}) R_z(2π·x_{π*((20ℓ+2i+2+δₗ) mod 80)}) ) ) ] |0⟩^(⊗10)

    Args:
        n_qubits (int): Number of qubits (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector is expected to have length 2*n_qubits*n_layers (80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): A list or array of length n_layers specifying the layer-specific overlap offsets δₗ.
                                      If None, defaults to [5, 5, 5, 5].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offsets: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * n_qubits * n_layers  # e.g., 80 for 10 qubits and 4 layers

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
        """Construct the quantum circuit for the Layer-Optimized Overlap Global QFT Map.

        Args:
            x (np.ndarray): Input feature vector of shape (2*n_qubits*n_layers,), with values normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            delta = self.offsets[ell]
            block_start = 20 * ell  # Each layer nominally uses 20 features
            for i in range(self.n_qubits):
                # Compute indices for the rotations with layer-specific offset
                idx_ry = (block_start + 2 * i + 1 + delta) % self.total_features
                idx_rz = (block_start + 2 * i + 2 + delta) % self.total_features

                # Map through the fixed dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles scaled by 2π
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply rotations on qubit i: first R_y then R_z
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply nearest-neighbor entanglement for layer ell via cyclic CNOT gates
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
        
        # Apply a shallow Quantum Fourier Transform to the entire qubit register
        qml.templates.QFT(wires=list(range(self.n_qubits)))
