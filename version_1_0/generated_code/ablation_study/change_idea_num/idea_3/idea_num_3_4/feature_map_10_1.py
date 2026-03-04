import numpy as np
import pennylane as qml

# Suppress specific numpy warnings for numerical operations
np.seterr(divide='ignore', over='ignore', invalid='ignore')

from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalEntanglementWithEigenvalueScaledRotations(BaseFeatureMap):
    """Hierarchical Entanglement with Eigenvalue-Scaled Rotations feature map.

    This feature map encodes an 80-dimensional, pre-normalized PCA feature vector on a 10-qubit circuit.
    The input features are first reordered using a fixed dual-objective permutation (π*) that is derived from
    explained variance, inter-feature correlations, and hardware connectivity. The reordered features are
    partitioned into four layers, each with an adjustable overlap offset δₗ (optimized offline via Bayesian
    or surrogate models, defaulting to 5 for each layer). Within each layer ℓ (ℓ = 0, 1, 2, 3) and for each qubit i
    (i = 0,...,9), the encoding is performed using sequential rotation gates with eigenvalue-scaled angles: 

      - An R_z rotation with angle = 2π · w[(20ℓ + 2i + 2 + δₗ) mod 80] · x[ π*((20ℓ + 2i + 2 + δₗ) mod 80) ]
      - Followed by an R_y rotation with angle = 2π · w[(20ℓ + 2i + 1 + δₗ) mod 80] · x[ π*((20ℓ + 2i + 1 + δₗ) mod 80) ]

    Here, w is a fixed vector of scaling weights (typically derived from PCA eigenvalues). After the rotations in
    each layer, a hierarchical entanglement operator U_hier is applied, which comprises:
      • U_local: Intra-cluster entanglement via cyclic CNOTs within two clusters (qubits 0-4 and qubits 5-9).
      • U_inter: Inter-cluster entanglement via CNOT gates connecting corresponding qubits across the two clusters.
    Finally, a shallow Quantum Fourier Transform (QFT) is applied globally as a mixer. All operations are fixed and non-trainable,
    ensuring a strictly linear encoding suitable for current NISQ devices.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have length 2 * n_qubits * n_layers
                        (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation (π*).
                                       If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): A list or array of length n_layers specifying the layer-specific overlap offsets δₗ.
                                      If None, defaults to [5, 5, 5, 5].
        weights (np.ndarray): A 1D numpy array of length 80 containing fixed scaling weights (e.g., derived from PCA eigenvalues).
                              If None, defaults to an array of ones.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None,
                 offsets: np.ndarray = None, weights: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * n_qubits * n_layers  # Expected to be 80 for 10 qubits and 4 layers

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

        # Initialize scaling weights w
        if weights is None:
            self.weights = np.ones(self.total_features)
        else:
            weights = np.array(weights)
            if weights.shape[0] != self.total_features:
                raise ValueError(f"Weights must be of length {self.total_features}.")
            self.weights = weights

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Entanglement with Eigenvalue-Scaled Rotations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Loop over each layer ℓ
        for ell in range(self.n_layers):
            delta = self.offsets[ell]
            block_start = 20 * ell  # Each layer nominally occupies 20 feature slots
            # For each qubit i in the layer
            for i in range(self.n_qubits):
                # Compute indices for rotations with the layer-specific offset δₗ
                idx_rz = (block_start + 2 * i + 2 + delta) % self.total_features
                idx_ry = (block_start + 2 * i + 1 + delta) % self.total_features

                # Map indices through π* to determine which feature to use
                feature_idx_rz = int(self.dual_permutation[idx_rz])
                feature_idx_ry = int(self.dual_permutation[idx_ry])

                # Compute rotation angles scaled by the eigenvalue-based weights
                angle_rz = 2 * np.pi * self.weights[feature_idx_rz] * x[feature_idx_rz]
                angle_ry = 2 * np.pi * self.weights[feature_idx_ry] * x[feature_idx_ry]

                # Apply the R_z rotation followed by the R_y rotation on qubit i
                qml.RZ(phi=angle_rz, wires=[i])
                qml.RY(phi=angle_ry, wires=[i])

            # Apply hierarchical entanglement operator U_hier^(ℓ) = U_local^(ℓ) · U_inter^(ℓ)
            # U_local: Intra-cluster entanglement within two clusters: qubits [0,1,2,3,4] and qubits [5,6,7,8,9]
            clusters = [list(range(0, self.n_qubits // 2)), list(range(self.n_qubits // 2, self.n_qubits))]
            for cluster in clusters:
                cluster_size = len(cluster)
                for j in range(cluster_size):
                    src = cluster[j]
                    tgt = cluster[(j + 1) % cluster_size]  # cyclic connection
                    qml.CNOT(wires=[src, tgt])
            # U_inter: Inter-cluster entanglement connecting corresponding qubits from the two clusters
            for j in range(self.n_qubits // 2):
                qml.CNOT(wires=[j, j + self.n_qubits // 2])

            # Apply a shallow global QFT as the global mixer.
            # Using the QFT template with explicit wires to ensure the operation is applied on the correct qubits.
            qml.templates.QFT(wires=list(range(self.n_qubits)))


# End of feature map implementation


# Example usage (if needed for testing):
# feature_map_instance = HierarchicalEntanglementWithEigenvalueScaledRotations()
# x = np.random.rand(feature_map_instance.total_features)
# feature_map_instance.feature_map(x)
