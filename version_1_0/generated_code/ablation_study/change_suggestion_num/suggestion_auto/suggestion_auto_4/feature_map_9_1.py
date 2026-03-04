import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformFullConnectivityWithLowWeightedResidualsFeatureMap(BaseFeatureMap):
    """Uniform Full Connectivity with Low Weighted Residuals Feature Map.

    This feature map divides an 80-dimensional input into 8 layers, each acting on 10 qubits.
    In every layer, each qubit is encoded using an R_y rotation with an angle of π times its assigned feature value.
    The assignment is determined by a single, fixed optimized permutation maintained across all layers.
    After the rotations, a residual skip connection is applied using an R_z rotation with angle π/8,
    and full connectivity entanglement is introduced by applying Controlled-Z (CZ) gates between every pair of qubits.

    The circuit constructed adheres to the formula:
      |Φ(x)⟩ = ∏ₗ₌₁⁸ [ (∏_{1 ≤ i < j ≤ 10} CZ(i,j)) · R_z(π/8) · ∏_{j=1}^{10} R_y(π · x_{p(j)+10*(l-1)}) ] |0⟩^(⊗10),
    where p is the fixed optimized permutation mapping.
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 n_layers: int = 8, 
                 residual_angle: float = np.pi/8,
                 optimized_permutation: list = None) -> None:
        """Initialize the Uniform Full Connectivity with Low Weighted Residuals Feature Map.

        Args:
            n_qubits (int): Number of qubits per layer (default is 10).
            n_layers (int): Number of layers (default is 8, corresponding to 80 features in total).
            residual_angle (float): Angle for the residual R_z rotation (default is π/8).
            optimized_permutation (list): Fixed permutation for feature assignment. If None, a default optimized permutation is used.
                                         The permutation should be a list of length n_qubits, and defines the mapping within each layer.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.residual_angle: float = residual_angle

        # Use a fixed optimized permutation if provided, otherwise use a default one
        # Default permutation chosen arbitrarily as an example: [2, 5, 8, 1, 7, 0, 4, 9, 6, 3]
        if optimized_permutation is None:
            if n_qubits != 10:
                # If not 10 qubits, default to identity permutation
                self.optimized_permutation = list(range(n_qubits))
            else:
                self.optimized_permutation = [2, 5, 8, 1, 7, 0, 4, 9, 6, 3]
        else:
            if len(optimized_permutation) != n_qubits:
                raise ValueError(f"Length of optimized_permutation must equal n_qubits ({n_qubits})")
            self.optimized_permutation = optimized_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Full Connectivity with Low Weighted Residuals Feature Map.

        The 80-dimensional input vector is divided into 8 layers, each operating on n_qubits qubits (default 10).
        For each layer:
          1. Each qubit is encoded with an R_y rotation by an angle π*x, where the feature index is remapped
             by a fixed, optimized permutation.
          2. A low-weight residual connection is applied via an R_z rotation with angle π/8 to blend the layer's state.
          3. Full connectivity entanglement is introduced using CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each feature normalized to [0, 1].
        """
        
        # Iterate over each layer
        for layer in range(self.n_layers):
            # Apply R_y rotations on each qubit using the fixed optimized permutation
            for qubit in range(self.n_qubits):
                # Calculate the feature index using the fixed permutation
                feature_index = self.optimized_permutation[qubit] + self.n_qubits * layer
                feature_value = x[feature_index]
                angle = np.pi * feature_value
                qml.RY(phi=angle, wires=[qubit])

            # Apply the residual skip connection via R_z rotation on all qubits
            for qubit in range(self.n_qubits):
                qml.RZ(phi=self.residual_angle, wires=[qubit])

            # Introduce full connectivity entanglement: apply CZ gate between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
