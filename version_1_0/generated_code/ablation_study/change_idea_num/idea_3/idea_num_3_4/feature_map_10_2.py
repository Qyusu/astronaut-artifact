import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PCAWeightedDualGlobalMixerMap(BaseFeatureMap):
    """PCA-Weighted Dual Global Mixer Map feature map.

    This feature map encodes an 80-dimensional, pre-normalized PCA feature vector on a 10-qubit circuit.
    Initially, the input features are reordered using a fixed dual-objective permutation (π*) that ranks
    features based on explained variance and inter-feature correlations. The reordered features are then
    partitioned into four layers. Each layer ℓ is assigned a layer-specific overlap offset δₗ (which can be
    optimized offline via advanced Bayesian or surrogate-model techniques, and defaults to 5 for each layer).
    Within each layer, every qubit is encoded by sequentially applying rotation gates whose angles are scaled
    by fixed weights derived from PCA eigenvalues. Specifically, for layer ℓ and qubit i (i = 0,...,9):

        • The R_z rotation is applied with angle
              2π * w[(20ℓ + 2i + 2 + δₗ) mod 80] * x[ π*((20ℓ + 2i + 2 + δₗ) mod 80) ],
        • Followed by the R_y rotation with angle
              2π * w[(20ℓ + 2i + 1 + δₗ) mod 80] * x[ π*((20ℓ + 2i + 1 + δₗ) mod 80) ].

    After the rotations in each layer, a standard nearest-neighbor entanglement operator (via cyclic CNOT gates) is
    applied to capture local correlations. Then an alternating global mixing operator, U_mix(ℓ), is applied:
      - If ℓ is even, U_mix(ℓ) applies a full Hadamard transform on all qubits.
      - If ℓ is odd, U_mix(ℓ) applies a shallow Quantum Fourier Transform (QFT) on all qubits.

    The overall circuit is constructed as the sequential product over layers:

        |Φ(x)⟩ = ∏ₗ₌₀³ [ U_mix(ℓ) · U_nn · ( ⨂₍i=0₎⁹ R_z(2π * w[(20ℓ+2i+2+δₗ) mod 80] * x_{π*((20ℓ+2i+2+δₗ) mod 80)})
                                              R_y(2π * w[(20ℓ+2i+1+δₗ) mod 80] * x_{π*((20ℓ+2i+1+δₗ) mod 80)}) ) ] |0⟩^(⊗10).

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have length 2 * n_qubits * n_layers (80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation (π*).
                                       If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): A list or array of length n_layers specifying the layer-specific overlap offsets δₗ.
                                      If None, defaults to [5, 5, 5, 5].
        weights (np.ndarray): A 1D numpy array of length 80 containing fixed scaling weights (derived from PCA eigenvalues).
                              If None, defaults to an array of ones.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, 
                 offsets: np.ndarray = None, weights: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * n_qubits * n_layers  # For 10 qubits and 4 layers, this is 80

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

        if weights is None:
            self.weights = np.ones(self.total_features)
        else:
            weights = np.array(weights)
            if weights.shape[0] != self.total_features:
                raise ValueError(f"Weights must be of length {self.total_features}.")
            self.weights = weights

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the PCA-Weighted Dual Global Mixer Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            delta = self.offsets[ell]
            block_start = 20 * ell
            # Apply rotations for each qubit in layer ell
            for i in range(self.n_qubits):
                # Compute indices for the rotations with the layer-specific offset
                idx_ry = (block_start + 2 * i + 1 + delta) % self.total_features
                idx_rz = (block_start + 2 * i + 2 + delta) % self.total_features

                # Map indices through the fixed dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles scaled by the PCA eigenvalue weights
                angle_ry = 2 * np.pi * self.weights[feature_idx_ry] * x[feature_idx_ry]
                angle_rz = 2 * np.pi * self.weights[feature_idx_rz] * x[feature_idx_rz]

                # Apply rotations on qubit i: first R_z then R_y
                qml.RZ(phi=angle_rz, wires=[i])
                qml.RY(phi=angle_ry, wires=[i])
            
            # Apply nearest-neighbor entanglement operator U_nn: cyclic CNOTs
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # Apply the global mixer U_mix for layer ell:
            # Even-numbered layers use a full global Hadamard transform
            if ell % 2 == 0:
                for i in range(self.n_qubits):
                    qml.Hadamard(wires=[i])
            else:
                # Odd-numbered layers use a shallow QFT on all qubits
                qml.QFT(wires=list(range(self.n_qubits)))
