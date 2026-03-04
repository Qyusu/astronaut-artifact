import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StreamlinedRingEntanglementPostMixingMap(BaseFeatureMap):
    """Streamlined Ring Entanglement Post-Mixing Map feature map.

    This feature map implements a streamlined quantum encoding by first reordering the 80 pre-normalized PCA
    features using a fixed dual-objective permutation (π*) that takes into account explained variance and
    inter-feature correlations. The reordered features are split into four layers (each with 20 features) to
    be encoded on a 10-qubit circuit by assigning two features per qubit. For each layer ℓ (ℓ = 0, 1, 2, 3)
    and each qubit i (i = 0, …, 9), an R_y rotation with angle 2π · x_{π*(20ℓ + 2i + 1)} is applied (using 0-indexing,
    this corresponds to the feature at index 20ℓ + 2i), followed by an R_z rotation with angle 2π · x_{π*(20ℓ + 2i + 2)}
    (i.e. feature at index 20ℓ + 2i + 1). After the dual-axis rotations, a shallow ring entanglement operator is
    applied, which couples each qubit i to qubit (i+1) modulo 10, forming a closed loop. Immediately after the
    entanglement, a global Hadamard transform (H^(⊗10)) is applied to mix the entangled state and promote
    long-range correlations. This design minimizes circuit depth while maintaining expressivity on NISQ devices.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector length must be 2 * n_qubits * n_layers
                        (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the dual-objective fixed permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None) -> None:
        """Initialize the Streamlined Ring Entanglement Post-Mixing Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D numpy array of length 2 * n_qubits * n_layers (80 by default)
                                           representing the dual-objective permutation π*.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * self.n_qubits * self.n_layers  # Expected to be 80 for 10 qubits and 4 layers

        if base_permutation is None:
            # Generate a fixed permutation for reproducibility using a fixed random seed
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Ring Entanglement Post-Mixing Map.

        The input x is expected to be a 1D numpy array of length 2 * n_qubits * n_layers (80 for 10 qubits and 4 layers),
        with each element normalized to the [0, 1] range. For each layer ℓ, the following operations are applied:
          1. For each qubit i:
             - Compute the index for the R_y rotation as: block_start + 2*i (corresponding to π*(20ℓ + 2i + 1) in 1-indexed form).
             - Compute the index for the R_z rotation as: block_start + 2*i + 1 (corresponding to π*(20ℓ + 2i + 2)).
             - Apply an R_y rotation with angle 2π * x[π*(index for R_y)] and an R_z rotation with angle 2π * x[π*(index for R_z)].
          2. Apply a shallow ring entanglement operator by applying CNOT gates connecting each qubit i to qubit (i+1) mod n_qubits.
          3. Apply a global Hadamard transform on all qubits to mix the entangled state.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        for ell in range(self.n_layers):
            block_start = 20 * ell  # Each layer uses 20 features
            for i in range(self.n_qubits):
                # Determine indices for rotations in the current layer
                idx_ry = block_start + 2 * i      # R_y rotation index (0-indexed equivalent of 20ℓ+2i+1)
                idx_rz = block_start + 2 * i + 1  # R_z rotation index (0-indexed equivalent of 20ℓ+2i+2)

                # Map through the dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles (scaled by 2π)
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply the R_y and R_z rotations on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])

            # Apply shallow ring entanglement: connect each qubit i to qubit (i+1) mod n_qubits
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Apply a global Hadamard transform on all qubits
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
