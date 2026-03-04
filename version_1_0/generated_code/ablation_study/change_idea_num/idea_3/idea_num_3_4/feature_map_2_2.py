import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class OverlappingMultiAxisPermutationMap(BaseFeatureMap):
    """Overlapping Multi-Axis Permutation Map feature map.

    This feature map distributes the 80 PCA-reduced features over 4 layers, where each layer encodes 20 features using two sequential rotations per qubit.
    Specifically, for each layer ℓ (ℓ = 0, …, 3) and each qubit i (i = 0, …, n_qubits-1), a cyclically shifted permutation is applied to assign the features as follows:
      - An R_y rotation with angle θ^(ℓ)_(i,y) = 2π · x[π^(ℓ)(2i+1)]
      - Followed by an R_z rotation with angle θ^(ℓ)_(i,z) = 2π · x[π^(ℓ)(2i+2)]
    where π^(ℓ) is obtained by cyclically shifting a base permutation π by ℓ positions. This procedure creates overlapping feature assignments across layers.
    After the rotations in each layer, a nearest-neighbor entanglement operator is applied by executing a ring of CNOT gates that couple each qubit with its adjacent neighbor.

    The overall circuit is given by:
      |Φ(x)⟩ = ∏_(ℓ=0)^3 [ U_ent^(ℓ) ( ⊗_(i=0)^(n_qubits-1) R_z(2π · x_{π^(ℓ)(2i+2)}) R_y(2π · x_{π^(ℓ)(2i+1)}) ) ] |0⟩^(⊗ n_qubits)

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10). 
        n_layers (int): Number of layers to encode the features (default: 4). The expected input feature vector length will be 2 * n_qubits * n_layers (i.e., 80 when n_qubits=10 and n_layers=4).
        base_permutation (np.ndarray): A 1D numpy array of length (2 * n_qubits * n_layers) representing the base permutation of feature indices.
                                       If None, a fixed permutation will be generated.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None) -> None:
        """Initialize the Overlapping Multi-Axis Permutation Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D array of length (2 * n_qubits * n_layers) for the base permutation.
                                           If None, a default fixed permutation will be generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = 2 * self.n_qubits * self.n_layers  # Expected to be 80 for 10 qubits and 4 layers

        # Initialize the base permutation
        if base_permutation is None:
            # Generate a fixed permutation for reproducibility
            np.random.seed(42)
            self.base_permutation: np.ndarray = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.base_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping Multi-Axis Permutation Map.

        The input x is expected to be a 1D numpy array of length (2 * n_qubits * n_layers) (e.g., 80 for n_qubits=10 and n_layers=4),
        with each value normalized to the range [0, 1].

        For each layer ℓ, a cyclically shifted version of the base permutation is computed as π^(ℓ) = shift(π, ℓ).
        Then, for each qubit i, the following operations are applied:
          - R_y rotation with angle 2π * x[ π^(ℓ)[2*i] ]
          - R_z rotation with angle 2π * x[ π^(ℓ)[2*i+1] ]
        After processing all qubits in the layer, nearest-neighbor entanglement is applied
        via a ring of CNOT gates connecting each qubit i to qubit (i+1) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (2 * n_qubits * n_layers,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer
        for ell in range(self.n_layers):
            # Compute the cyclically shifted permutation for the current layer
            perm_layer = np.roll(self.base_permutation, shift=ell)
            
            # Apply sequential rotations for each qubit in the layer
            for i in range(self.n_qubits):
                # Determine indices for the rotations from the shifted permutation
                # Using the convention: R_y uses the feature at position (2*i) and R_z uses the feature at position (2*i+1)
                idx_ry: int = int(perm_layer[2 * i])
                idx_rz: int = int(perm_layer[2 * i + 1])
                
                # Compute rotation angles
                angle_ry: float = 2 * np.pi * x[idx_ry]
                angle_rz: float = 2 * np.pi * x[idx_rz]
                
                # Apply the rotations on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply nearest-neighbor entanglement via a ring of CNOT gates
            for i in range(self.n_qubits):
                target: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
