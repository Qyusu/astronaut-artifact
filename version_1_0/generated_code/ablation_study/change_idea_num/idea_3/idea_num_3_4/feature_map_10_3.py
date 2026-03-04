import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalEntanglementWithEigenvalueScaledRotations(BaseFeatureMap):
    """Hierarchical Entanglement with Eigenvalue-Scaled Rotations feature map.

    This feature map encodes an 80-dimensional, pre-normalized PCA feature vector on a 10-qubit circuit.
    The input features are first reordered using a fixed dual-objective permutation (π*) that leverages explained
    variance, inter-feature correlations, and hardware connectivity. The reordered features are partitioned
    into four layers, each with an adaptive, layer-specific overlap offset δₗ (optimized offline via advanced
    Bayesian methods, defaulting to 5 for each layer). For every layer ℓ and each qubit i, the encoding is
    performed by applying sequential rotation gates with angles scaled by fixed weights derived from PCA eigenvalues.
    Specifically, for layer ℓ and qubit i, the rotations are defined as follows (using 0-index conventions):

      • R_z rotation with angle = 2π * w[k_rz] * x[k_rz],
        where k_rz = (20ℓ + 2i + 2 + δₗ) mod 80, and w is the PCA eigenvalue scaling vector.
      • R_y rotation with angle = 2π * w[k_ry] * x[k_ry],
        where k_ry = (20ℓ + 2i + 1 + δₗ) mod 80.

    After the rotations, a hierarchical entanglement operator is applied, consisting of two stages:
      • U_local^(ℓ): Intra-cluster entanglement formed by cyclic CNOT gates within two clusters (e.g., qubits 0-4 and 5-9).
      • U_inter^(ℓ): Inter-cluster entanglement connecting the two clusters (e.g., CNOTs from qubit j in cluster 1 to qubit j in cluster 2).
    Finally, a global Hadamard transform H^(⊗10) is applied to mix the entire state and consolidate local and global correlations.

    The overall circuit is given by:

      |Φ(x)⟩ = ∏ₗ₌₀³ [ H^(⊗10) · U_inter^(ℓ) · U_local^(ℓ) · ( ⨂₍i=0₎⁹ [ R_z(2π * w[k_rz] * x[k_rz] ) · R_y(2π * w[k_ry] * x[k_ry] ) ] ) ] |0⟩^(⊗10),

    where the index k_rz is defined as (20ℓ + 2i + 2 + δₗ) mod 80 and k_ry as (20ℓ + 2i + 1 + δₗ) mod 80.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have length 2 * n_qubits * n_layers
                        (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation (π*).
                                       If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): A list or array of length n_layers providing the layer-specific overlap offsets (δₗ).
                                      If None, defaults to [5, 5, 5, 5].
        weights (np.ndarray): A 1D numpy array of length 80 containing fixed scaling weights (e.g., derived from PCA eigenvalues).
                              If None, defaults to an array of ones.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None,
                 offsets: np.ndarray = None, weights: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * n_qubits * n_layers  # Expected to be 80

        # Initialize layer-specific overlap offsets δₗ
        if offsets is None:
            self.offsets = [5] * n_layers
        else:
            offsets = np.array(offsets)
            if offsets.shape[0] != n_layers:
                raise ValueError(f"Offsets must be of length {n_layers}.")
            self.offsets = offsets.tolist()

        # Initialize the fixed dual-objective permutation π*
        if base_permutation is None:
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

        # Initialize PCA eigenvalue scaling weights
        if weights is None:
            self.weights = np.ones(self.total_features)
        else:
            weights = np.array(weights)
            if weights.shape[0] != self.total_features:
                raise ValueError(f"Weights must be of length {self.total_features}.")
            self.weights = weights

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Entanglement with Eigenvalue-Scaled Rotations feature map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            delta = self.offsets[ell]
            block_start = 20 * ell  # Each layer occupies 20 feature positions
            # Apply rotational encoding for each qubit in the layer
            for i in range(self.n_qubits):
                # Compute indices for R_z and R_y rotations with layer-specific offset
                idx_rz = (block_start + 2 * i + 2 + delta) % self.total_features
                idx_ry = (block_start + 2 * i + 1 + delta) % self.total_features

                # Map indices through the fixed permutation π*
                feature_idx_rz = int(self.dual_permutation[idx_rz])
                feature_idx_ry = int(self.dual_permutation[idx_ry])

                # Compute rotation angles scaled by PCA eigenvalue weights
                angle_rz = 2 * np.pi * self.weights[feature_idx_rz] * x[feature_idx_rz]
                angle_ry = 2 * np.pi * self.weights[feature_idx_ry] * x[feature_idx_ry]

                # Apply R_z and then R_y rotations on qubit i
                qml.RZ(phi=angle_rz, wires=[i])
                qml.RY(phi=angle_ry, wires=[i])

            # Hierarchical entanglement operator U_hier^(ell) = U_local^(ell) · U_inter^(ell)
            # U_local: Intra-cluster entanglement.
            # For instance, form two clusters: Cluster 1 = qubits 0-4, Cluster 2 = qubits 5-9
            clusters = [list(range(0, self.n_qubits // 2)), list(range(self.n_qubits // 2, self.n_qubits))]
            for cluster in clusters:
                for j in range(len(cluster)):
                    src = cluster[j]
                    tgt = cluster[(j + 1) % len(cluster)]
                    qml.CNOT(wires=[src, tgt])
            # U_inter: Inter-cluster entanglement connecting corresponding qubits from the two clusters
            for j in range(self.n_qubits // 2):
                qml.CNOT(wires=[j, j + self.n_qubits // 2])

            # Apply a global Hadamard transform on all qubits to mix local and global correlations
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
