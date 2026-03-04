import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MinimalistDualAxisPostEntanglementMap(BaseFeatureMap):
    """Minimalist Dual-Axis Post-Entanglement Map feature map.

    This feature map reorders the 80 PCA features using a fixed dual-objective permutation (π*) that leverages both
    explained variance and inter-feature correlations. The permuted features are segmented into four layers (20 features per layer)
    and are encoded on a 10-qubit circuit by assigning two features per qubit. For each layer ℓ (ℓ = 0, 1, 2, 3) and each qubit i (i = 0, …, 9):
      - An R_y rotation is applied with angle 2π·x[π*(20ℓ + 2i + 1)] (using 0-indexing, this corresponds to index 20ℓ + 2i),
      - Followed by an R_z rotation with angle 2π·x[π*(20ℓ + 2i + 2)] (i.e. index 20ℓ + 2i + 1).
    After the rotations, a standard nearest-neighbor entanglement block is applied via sequential CNOT gates connecting adjacent qubits,
    and finally a global Hadamard transform (H^(⊗10)) is applied to the entangled state to emphasize long-range correlations.

    The overall circuit transformation is given by:
      |Φ(x)⟩ = ∏ₗ₌₀³ [ H^(⊗10) · U_nn · ( ⨂₍i=0₎⁹ R_z(2π·x_{π*(20ℓ+2i+2)}) R_y(2π·x_{π*(20ℓ+2i+1)}) ) ] |0⟩^(⊗10)

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have length 2 * n_qubits * n_layers (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the dual-objective fixed permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None) -> None:
        """Initialize the Minimalist Dual-Axis Post-Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D numpy array of length 80 representing the dual-objective permutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * self.n_qubits * self.n_layers

        if base_permutation is None:
            # Generate a fixed permutation for reproducibility
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Minimalist Dual-Axis Post-Entanglement Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to the [0, 1] range.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Iterate over each layer
        for ell in range(self.n_layers):
            block_start = 20 * ell
            # Apply R_y and R_z rotations for each qubit
            for i in range(self.n_qubits):
                # Determine the indices for the rotations within the current layer
                idx_ry = block_start + 2 * i       # Corresponds to π*(20ℓ + 2i + 1) in 1-indexed notation (0-indexed here)
                idx_rz = block_start + 2 * i + 1   # Corresponds to π*(20ℓ + 2i + 2)

                # Map features through the dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles (scaled by 2π)
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply the dual-axis rotations on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply nearest-neighbor entanglement (U_nn) via sequential CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply a global Hadamard transform on all qubits
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
