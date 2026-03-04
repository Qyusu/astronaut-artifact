import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SurrogateOptimizedOverlapWithPartialHadamardMixerMap(BaseFeatureMap):
    """Surrogate-Optimized Overlap with Partial Hadamard Mixer Map feature map.

    This feature map encodes an 80-dimensional pre-normalized PCA feature vector on a 10-qubit circuit.
    The input features are first reordered using a fixed dual-objective permutation (π*) that balances explained
    variance and inter-feature correlations. The permuted features are partitioned into four layers, each with a
    layer-specific overlap offset δₗ (optimized offline, e.g., via Bayesian methods, defaulting to 5 for each layer).
    In each layer ℓ (ℓ = 0, 1, 2, 3) and for each qubit i (i = 0,...,9), two sequential rotations are applied:
      - An R_z rotation with angle 2π * x[π*((20ℓ + 2i + 2 + δₗ) mod 80)]
      - Followed by an R_y rotation with angle 2π * x[π*((20ℓ + 2i + 1 + δₗ) mod 80)]
    These rotations constitute a strictly linear, non-trainable encoding of the input data. Next, a standard
    nearest-neighbor entanglement operator (U_nn) is applied via cyclic CNOT gates to capture local correlations.
    Finally, a partial global mixing operator (U_partial) is implemented by applying a Hadamard gate only on even-
    indexed qubits (i.e., qubits 0, 2, 4, 6, 8), while odd-indexed qubits remain unchanged. This partial
    mixing helps to balance global state mixing with circuit depth, enhancing noise resilience.

    Overall, the circuit implements:
        |Φ(x)⟩ = ∏ₗ₌₀⁳ [ U_partial · U_nn · ( ⨂₍i=0₎⁹ R_z(2π·x_{π*((20ℓ+2i+2+δₗ) mod 80)}) · R_y(2π·x_{π*((20ℓ+2i+1+δₗ) mod 80)}) ) ] |0⟩^(⊗10)

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector length must be 2*n_qubits*n_layers
                        (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation (π*).
                                       If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): An array or list of length n_layers specifying the layer-specific overlap offsets δₗ.
                                      If None, defaults to [5, 5, 5, 5].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offsets: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * self.n_qubits * self.n_layers  # Should be 80 for 10 qubits and 4 layers

        if offsets is None:
            self.offsets = [5] * n_layers
        else:
            offsets = np.array(offsets)
            if offsets.shape[0] != n_layers:
                raise ValueError(f"Offsets must be of length {n_layers}.")
            self.offsets = offsets.tolist()

        if base_permutation is None:
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Surrogate-Optimized Overlap with Partial Hadamard Mixer Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            # Determine the layer-specific overlap offset
            delta = self.offsets[ell]
            block_start = 20 * ell  # Each layer nominally uses 20 features
            # Apply rotations for each qubit in the current layer
            for i in range(self.n_qubits):
                # Compute indices for rotations with overlap offset
                # R_z rotation index: (20*ell + 2*i + 2 + delta) mod total_features
                # R_y rotation index: (20*ell + 2*i + 1 + delta) mod total_features
                idx_rz = (block_start + 2 * i + 2 + delta) % self.total_features
                idx_ry = (block_start + 2 * i + 1 + delta) % self.total_features

                # Map these indices through the fixed dual-objective permutation π*
                feature_idx_rz = int(self.dual_permutation[idx_rz])
                feature_idx_ry = int(self.dual_permutation[idx_ry])

                # Calculate rotation angles (scaled by 2π)
                angle_rz = 2 * np.pi * x[feature_idx_rz]
                angle_ry = 2 * np.pi * x[feature_idx_ry]

                # Apply the rotations on qubit i in the order: R_z then R_y
                qml.RZ(phi=angle_rz, wires=[i])
                qml.RY(phi=angle_ry, wires=[i])
            
            # Apply the standard nearest-neighbor entanglement operator (U_nn):
            # Implemented as cyclic CNOT gates connecting each qubit i to qubit (i+1) mod n_qubits
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Apply the partial global mixing operator U_partial:
            # For even-indexed qubits (i.e., qubits with i mod 2 == 0), apply a Hadamard gate; for others, apply the identity
            for i in range(self.n_qubits):
                if i % 2 == 0:
                    qml.Hadamard(wires=[i])
        
        # The complete circuit preparation is finished.
