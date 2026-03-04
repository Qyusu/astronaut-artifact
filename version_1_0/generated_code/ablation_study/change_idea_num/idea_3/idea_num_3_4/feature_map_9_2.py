import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HardwareAwareClusteredEntanglementMap(BaseFeatureMap):
    """Hardware-Aware Clustered Entanglement Map feature map.

    This feature map reorders an 80-dimensional pre-normalized PCA feature vector using a fixed dual-objective
    permutation (π*) that is based on explained variance and pairwise correlations. The permutation can be periodically
    recalibrated using up-to-date hardware performance metrics. The reordered features are segmented into four overlapping
    layers using a fixed overlap offset δ (default δ = 5, with layer-specific offsets provided via the 'offsets' parameter).
    Within each layer ℓ, for each qubit i (i = 0,..., n_qubits-1), the encoding is performed by applying sequential rotations:
      - An R_y rotation with angle 2π · x[π*((20ℓ + 2i + 1 + δₗ) mod 80)]
      - Followed by an R_z rotation with angle 2π · x[π*((20ℓ + 2i + 2 + δₗ) mod 80)]
    A standard nearest-neighbor entanglement operator U_nn (implemented via cyclic CNOT gates) is then applied.
    This is further enhanced by an additional clustering operator U_cluster, which applies another round of nearest-neighbor
    entanglement followed by extra CNOT connections for selected qubit pairs (set S) determined by feature correlations
    and refined via hardware calibration. Finally, a global Hadamard transform H^(⊗n_qubits) is applied to distribute 
    local correlations across the circuit.

    The overall transformation is:
      |Φ(x)⟩ = ∏ₗ₌₀³ [ H^(⊗n_qubits) · U_cluster · U_nn ( ⨂₍i=0₎^(n_qubits-1) R_z(2π · x_{π*((20ℓ+2i+2+δₗ) mod 80)})
                                  R_y(2π · x_{π*((20ℓ+2i+1+δₗ) mod 80)}) ) ] |0⟩^(⊗n_qubits)

    where U_cluster = U_nn × (∏_{(i,j)∈S} CNOT(i,j)).

    Args:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        n_layers (int): Number of layers (default is 4). The input feature vector must have length 2*n_qubits*n_layers (80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): Optional 1D numpy array of length 80 representing the fixed dual-objective permutation (π*).
                                       If None, a fixed permutation is generated for reproducibility.
        offsets (list or np.ndarray): A list or array of length n_layers providing the layer-specific overlap offsets δₗ.
                                      If None, defaults to [5, 5, 5, 5].
        extra_couplings (list of tuples): A list of qubit pairs (tuples) defining additional CNOT couplings for U_cluster.
                                          If None, defaults to a choice of next-nearest neighbor couplings:
                                          [(0,2), (1,3), (2,4), (3,5), (4,6), (5,7), (6,8), (7,9), (8,0), (9,1)].
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, 
                 offsets: np.ndarray = None, extra_couplings: list = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * n_qubits * n_layers  # Should be 80 for 10 qubits and 4 layers

        # Set up layer-specific overlap offsets
        if offsets is None:
            self.offsets = [5] * n_layers
        else:
            offsets = np.array(offsets)
            if offsets.shape[0] != n_layers:
                raise ValueError(f"Offsets must be of length {n_layers}.")
            self.offsets = offsets.tolist()

        # Set up the fixed dual-objective permutation π*
        if base_permutation is None:
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

        # Set up extra couplings for the clustered entanglement operator U_cluster
        if extra_couplings is None:
            # Default extra couplings based on next-nearest neighbor structure
            self.extra_couplings = [(0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8), (7, 9), (8, 0), (9, 1)]
        else:
            self.extra_couplings = extra_couplings

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hardware-Aware Clustered Entanglement Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values pre-normalized to the [0, 1] range.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            delta = self.offsets[ell]
            block_start = 20 * ell  # Each layer nominally uses 20 features
            # Encode each qubit with sequential rotations based on the permuted features
            for i in range(self.n_qubits):
                # Calculate indices for the rotations with layer-specific offset delta
                idx_ry = (block_start + 2*i + 1 + delta) % self.total_features
                idx_rz = (block_start + 2*i + 2 + delta) % self.total_features

                # Map the computed indices through the fixed dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply R_y and R_z rotations on qubit i (order: R_y then R_z, as typical in our design)
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply nearest-neighbor entanglement operator U_nn: cyclic CNOTs
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # Apply the extra clustered entanglement operator U_cluster:
            # First, apply another round of nearest-neighbor entanglement
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            # Then apply additional CNOTs for each pair in the extra couplings set S
            for (i, j) in self.extra_couplings:
                qml.CNOT(wires=[i, j])
            
            # Apply a global Hadamard transform on all qubits to distribute correlations
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
