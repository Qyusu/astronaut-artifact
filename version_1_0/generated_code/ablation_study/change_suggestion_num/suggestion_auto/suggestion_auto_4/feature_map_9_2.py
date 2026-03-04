import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformIdentityResidualWithFullConnectivityFeatureMap(BaseFeatureMap):
    """Uniform Identity Residual with Full Connectivity Feature Map.

    This feature map partitions an 80-dimensional input into 8 layers of 10 qubits (default),
    where in each layer every qubit is encoded using an R_y rotation with an angle equal to π times
    its assigned normalized feature value. The feature-to-qubit assignment is determined by a single,
    fixed optimized permutation maintained across layers. Immediately after the rotations, full connectivity
    entanglement is established by applying controlled-Z (CZ) gates between every pair of qubits.
    Finally, an identity residual connection is applied via the Identity gate, effectively transferring
    the quantum state unmodified between layers.

    The circuit follows the formula:
        |Φ(x)⟩ = ∏ₗ₌₁⁸ [ (∏_{1 ≤ i < j ≤ 10} CZ(i, j)) · I · ∏_{j=1}^{10} R_y(π · x_{p(j)+10*(l-1)}) ] |0⟩^(⊗10),
    where p is the fixed optimized permutation mapping.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 n_layers: int = 8,
                 optimized_permutation: list = None) -> None:
        """Initialize the Uniform Identity Residual with Full Connectivity Feature Map.

        Args:
            n_qubits (int): Number of qubits per layer. Default is 10.
            n_layers (int): Number of layers. Default is 8, corresponding to 80 features total.
            optimized_permutation (list): A fixed permutation for feature assignment. If None, a default
                                          permutation is used. For 10 qubits, the default is set to
                                          [2, 5, 8, 1, 7, 0, 4, 9, 6, 3].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Set the fixed optimized permutation
        if optimized_permutation is None:
            if n_qubits != 10:
                # Fall back to identity permutation if number of qubits is not 10
                self.optimized_permutation = list(range(n_qubits))
            else:
                self.optimized_permutation = [2, 5, 8, 1, 7, 0, 4, 9, 6, 3]
        else:
            if len(optimized_permutation) != n_qubits:
                raise ValueError(f"Length of optimized_permutation must equal n_qubits ({n_qubits}).")
            self.optimized_permutation = optimized_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Identity Residual with Full Connectivity Feature Map.

        The 80-dimensional input vector is divided into n_layers layers, each acting on n_qubits qubits.
        In each layer:
          1. Each qubit is encoded with an R_y rotation by an angle π*x, where the feature index is remapped
             via a fixed, optimized permutation.
          2. An identity residual connection is applied by executing the Identity gate on each qubit.
          3. Full connectivity entanglement is introduced by applying a CZ gate between every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with features pre-normalized to the appropriate range.
        """
        
        # Process each layer sequentially
        for layer in range(self.n_layers):
            # Apply R_y rotations on each qubit based on the permuted feature assignment
            for qubit in range(self.n_qubits):
                feature_index = self.optimized_permutation[qubit] + self.n_qubits * layer
                feature_value = x[feature_index]
                angle = np.pi * feature_value
                qml.RY(phi=angle, wires=[qubit])

            # Apply the identity residual connection (skip connection)
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])

            # Apply full connectivity entanglement: CZ gate between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
