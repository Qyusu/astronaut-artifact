import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayerOptimizedOverlapWithDualGlobalMixMap(BaseFeatureMap):
    """Layer-Optimized Overlap with Dual Global Mix Map feature map.

    This feature map reorders the 80-dimensional pre-normalized PCA features using a fixed dual-objective
    permutation (π*) that is derived from both explained variance and inter-feature correlations. The permuted
    features are then divided into four layers with adjustable overlap offsets (δ₀, δ₁, δ₂, δ₃). For each
    layer ℓ (ℓ = 0, 1, 2, 3) and for each qubit i (i = 0, …, n_qubits-1), the following operations are applied:
      • An R_y rotation with angle 2π · x[ π*((20ℓ + 2i + 1 + δₗ) mod (2*n_qubits*n_layers)) ]
      • Followed by an R_z rotation with angle 2π · x[ π*((20ℓ + 2i + 2 + δₗ) mod (2*n_qubits*n_layers)) ]
    After these rotations, a global Hadamard transform (H^(⊗n_qubits)) is applied, followed by a nearest-
    neighbor entanglement block (using CNOT gates between adjacent qubits), and finally a shallow Quantum
    Fourier Transform (QFT) is executed to further propagate the encoded information.

    The overall circuit implements:
        |Φ(x)⟩ = ∏ₗ₌₀³ [ U_{QFT} · U_{nn} · H^(⊗n_qubits) · ( ⨂ᵢ₌₀^(n_qubits-1) R_z(2π · x_{π*((20ℓ+2i+2+δₗ) mod (2*n_qubits*n_layers))})
                                              R_y(2π · x_{π*((20ℓ+2i+1+δₗ) mod (2*n_qubits*n_layers))}) ) ] |0⟩^(⊗n_qubits).

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The expected input feature vector length is 2 * n_qubits * n_layers
                        (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 2 * n_qubits * n_layers representing the fixed dual-objective
                                       permutation π*. If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): A list of length n_layers specifying the overlap offsets δ for each layer.
                                      If None, defaults to [5, 5, 5, 5].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offsets: np.ndarray = None) -> None:
        """Initialize the Layer-Optimized Overlap with Dual Global Mix Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D numpy array of length 2*n_qubits*n_layers representing the fixed permutation π*.
            offsets (list or np.ndarray): Optional list/array of length n_layers for the overlap offsets δ. Defaults to [5, 5, 5, 5].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * self.n_qubits * self.n_layers  # e.g., 80 for 10 qubits and 4 layers

        if offsets is None:
            self.offsets = [5] * self.n_layers
        else:
            offsets = np.array(offsets)
            if offsets.shape[0] != self.n_layers:
                raise ValueError(f"Offsets must be of length {self.n_layers}.")
            self.offsets = offsets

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
        """Construct the quantum circuit for the Layer-Optimized Overlap with Dual Global Mix Map.

        The input x must be a 1D numpy array of length 2 * n_qubits * n_layers (e.g., 80 for 10 qubits and 4 layers),
        with each element normalized to the [0,1] range. For each layer ℓ, and for each qubit i, the following is performed:
          1. Compute the indices for the rotations with overlap using the layer-specific offset δₗ:
                idx_Ry = (20*ℓ + 2*i + 1 + δₗ) mod total_features
                idx_Rz = (20*ℓ + 2*i + 2 + δₗ) mod total_features
          2. Map these indices through the dual-objective permutation π* to select the feature values.
          3. Apply an R_y rotation with angle 2π * x[π*(idx_Ry)] followed by an R_z rotation with angle 2π * x[π*(idx_Rz)] on qubit i.
          4. Apply a global Hadamard transform (H^(⊗n_qubits)).
          5. Apply nearest-neighbor entanglement via sequential CNOT gates.
          6. Apply a shallow Quantum Fourier Transform (QFT) on all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            # For each qubit in the current layer
            for i in range(self.n_qubits):
                # Retrieve the layer-specific offset
                delta = self.offsets[ell]
                # Calculate indices for R_y and R_z rotations with overlap
                idx_ry = (20 * ell + 2 * i + 1 + delta) % self.total_features
                idx_rz = (20 * ell + 2 * i + 2 + delta) % self.total_features

                # Map indices through the fixed dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles scaled by 2π
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply R_y followed by R_z rotation on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply a global Hadamard transform on all qubits
            for wire in range(self.n_qubits):
                qml.Hadamard(wires=[wire])
            
            # Apply nearest-neighbor entanglement (U_nn) via sequential CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply a shallow Quantum Fourier Transform (U_QFT) on all qubits
            qml.QFT(wires=list(range(self.n_qubits)))
