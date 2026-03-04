import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingGlobalMixerWithBayesianTunedOverlapMap(BaseFeatureMap):
    """Quantum feature map implementing alternating global mixers with Bayesian-tuned overlap.

    This feature map first reorders the 80-dimensional, pre-normalized PCA features using a fixed dual-objective
    permutation (π*) that balances explained variance and inter-feature correlations. The permuted features are then
    segmented into four layers. Each layer ℓ is assigned a layer-specific overlap offset δₗ (optimized offline via
    Bayesian methods, defaulting to 5 for each layer). For each layer ℓ (ℓ = 0, 1, 2, 3) and for each qubit i (i = 0, …, n_qubits-1),
    the circuit applies an R_y rotation with angle 2π · x[π*((20ℓ + 2i + 1 + δₗ) mod 80)] followed by an R_z rotation with angle 2π · x[π*((20ℓ + 2i + 2 + δₗ) mod 80)].
    A nearest-neighbor entanglement operator is then applied via cyclic CNOT gates. The global mixing operator alternates
    between layers: even-numbered layers apply a global Hadamard transform to create a uniform superposition, while
    odd-numbered layers utilize a shallow Quantum Fourier Transform (QFT) to extract frequency-domain correlations.

    Overall, the circuit implements:
      |Φ(x)⟩ = ∏ₗ₌₀³ [ U_mix(ℓ) · U_nn ( ⨂₍i=0₎⁹ R_y(2π · x_{π*((20ℓ+2i+1+δₗ) mod 80)}) R_z(2π · x_{π*((20ℓ+2i+2+δₗ) mod 80)}) ) ] |0⟩^(⊗n_qubits)
    where
      U_nn is the cyclic nearest-neighbor entanglement operator,
      U_mix(ℓ) = H^(⊗n_qubits) if ℓ is even, and U_mix(ℓ) = QFT on all qubits if ℓ is odd.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have length 2*n_qubits*n_layers (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation (π*).
                                       If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): A list or array of length n_layers specifying the layer-specific overlap offsets δₗ.
                                      If None, defaults to [5, 5, 5, 5].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offsets: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * self.n_qubits * self.n_layers  # Expected to be 80 for 10 qubits and 4 layers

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
        """Construct the quantum circuit for the Alternating Global Mixer with Bayesian-Tuned Overlap Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to the [0, 1] range.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            delta = self.offsets[ell]
            block_start = 20 * ell
            # Apply rotations for each qubit in layer ell
            for i in range(self.n_qubits):
                # Compute indices with layer-specific overlap offset
                idx_ry = (block_start + 2 * i + 1 + delta) % self.total_features
                idx_rz = (block_start + 2 * i + 2 + delta) % self.total_features

                # Map indices through the fixed dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply R_y rotation followed by R_z rotation on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply nearest-neighbor entanglement (cyclic CNOT chain)
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # Apply the alternating global mixer based on the layer index
            if ell % 2 == 0:
                # Even layers: apply global Hadamard transform
                for i in range(self.n_qubits):
                    qml.Hadamard(wires=[i])
            else:
                # Odd layers: apply a shallow Quantum Fourier Transform
                qml.QFT(wires=list(range(self.n_qubits)))
