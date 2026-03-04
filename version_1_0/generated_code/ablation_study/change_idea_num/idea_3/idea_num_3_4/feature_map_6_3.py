import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PostEntanglementOverlappingMinimalistMap(BaseFeatureMap):
    """Post-Entanglement Overlapping Minimalist Map feature map.

    This feature map implements a minimalist, linear encoding strategy. First, the 80 pre-normalized PCA features
    are reordered using a fixed dual-objective permutation (π*) that is determined by both explained variance
    and inter-feature correlations. The permuted features are then partitioned into four overlapping layers,
    where an overlap is introduced via a fixed offset δ (default value 5). In each layer ℓ (ℓ = 0, 1, 2, 3) and for
    each qubit i (i = 0, …, n_qubits-1), the circuit applies two sequential rotations:
      • An R_y rotation with angle 2π · x[ π*((20ℓ + 2i + 1 + δ) mod 80) ]
      • Followed by an R_z rotation with angle 2π · x[ π*((20ℓ + 2i + 2 + δ) mod 80) ]
    These operations yield a non-trainable linear encoding of the input. Within each layer, a nearest-neighbor
    entanglement block (implemented via CNOT gates connecting adjacent qubits) fuses local feature correlations.
    After all layers have been processed, a single global Hadamard transform (applied to all qubits) provides
    robust long-range mixing of the entangled state, producing the final quantum feature state.

    The overall circuit is given by:

      |Φ(x)⟩ = H^(⊗n_qubits) [ ∏_{ℓ=0}^{3} ( U_ent^(ℓ) ( ⨂_{i=0}^{n_qubits-1} R_z(2π · x_{π*((20ℓ+2i+2+δ) mod 80)})
                                  R_y(2π · x_{π*((20ℓ+2i+1+δ) mod 80)}) ) ) ] |0⟩^(⊗n_qubits)

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The expected input feature vector length is 2 * n_qubits * n_layers
                        (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed dual-objective permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
        offset (int): Constant offset δ to introduce overlap in layer segmentation (default: 5).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, offset: int = 5) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.offset = offset
        self.total_features = 2 * self.n_qubits * self.n_layers  # Expected to be 80 for default parameters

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
        """Construct the quantum circuit for the Post-Entanglement Overlapping Minimalist Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to the [0, 1] range.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer sequentially
        for ell in range(self.n_layers):
            # For each qubit in the current layer, apply dual-axis rotations using overlapping segmentation
            for i in range(self.n_qubits):
                # Compute indices using the formula with offset:
                #   index for R_y = (20 * ell + 2 * i + 1 + offset) mod total_features
                #   index for R_z = (20 * ell + 2 * i + 2 + offset) mod total_features
                idx_ry = (20 * ell + 2 * i + 1 + self.offset) % self.total_features
                idx_rz = (20 * ell + 2 * i + 2 + self.offset) % self.total_features

                # Map these indices through the fixed dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles (using 2π scaling)
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply the rotations on qubit i: first R_y then R_z
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply nearest-neighbor entanglement for the current layer using CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # After processing all layers, apply a global Hadamard transform on all qubits
        for i in range(self.n_qubits):
            qml.Hadamard(wires=[i])
