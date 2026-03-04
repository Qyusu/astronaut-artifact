import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PostEntanglementIdentityResidualFullConnectivityFeatureMap(BaseFeatureMap):
    """Post-Entanglement Identity Residual Full Connectivity Feature Map.

    This feature map embeds an 80-dimensional PCA-reduced input into a quantum state distributed over 8 layers on a fixed 10-qubit
    system. In each layer, 10 features are encoded via fixed R_y rotations with an angle of π times the corresponding feature value.
    A fixed, optimized permutation (with an optional slight cyclic shift) is used to map features to qubits according to the rule:
        global_feature_index = layer * n_qubits + base_permutation[(j + δ) mod n_qubits]
    where δ is the cyclic shift (set to the layer index if enabled).

    Immediately after encoding, full connectivity entanglement is applied by executing CZ gates between every pair of qubits.
    Finally, a post-entanglement identity residual connection is implemented by applying an Identity gate on each qubit,
    effectively preserving the pre-entanglement encoded state.

    The overall unitary transformation implemented is given by:
        |Φ(x)⟩ = ∏ₗ₌₁⁸ [ (∏₁≤i<j≤10 CZ(i,j)) · I · (∏ⱼ₌₁¹⁰ R_y(π · x₍p(j)+10(l-1)₎)) ] |0⟩^(⊗10)
    """
    
    def __init__(self,
                 n_qubits: int = 10,
                 n_layers: int = 8,
                 base_permutation: list = None,
                 use_cyclic_shift: bool = True) -> None:
        """Initialize the Post-Entanglement Identity Residual Full Connectivity Feature Map.

        Args:
            n_qubits (int): Number of qubits per layer. Default is 10 for a 10-qubit simulator.
            n_layers (int): Number of layers. Default is 8 (which covers 80 features in total).
            base_permutation (list): A fixed, optimized permutation mapping for feature re-mapping. If None, defaults to the identity permutation.
            use_cyclic_shift (bool): Whether to apply a slight cyclic shift across layers for diversity. Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.use_cyclic_shift = use_cyclic_shift

        # Use the provided base permutation or default to the identity permutation
        if base_permutation is None:
            self.base_permutation = list(range(n_qubits))
        else:
            if len(base_permutation) != n_qubits:
                raise ValueError(f"base_permutation must have length equal to n_qubits ({n_qubits}).")
            self.base_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Post-Entanglement Identity Residual Full Connectivity Feature Map.

        The 80-dimensional input vector is divided into n_layers groups of n_qubits features. For each layer:
          1. Feature Encoding: Each qubit is rotated using an R_y gate with an angle of π multiplied by the corresponding feature value.
             The feature-to-qubit mapping is defined by a fixed permutation with an optional cyclic shift:
                 global_index = layer * n_qubits + base_permutation[(j + δ) mod n_qubits]
             where δ = layer if use_cyclic_shift is True, otherwise δ = 0.
          2. Full Connectivity Entanglement: CZ gates are applied between every pair of qubits to enforce global correlations.
          3. Post-Entanglement Identity Residual: An Identity gate is applied on each qubit to propagate the pre-entanglement encoded state.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element scaled appropriately in [0.0, 1.0].
        """
        # Validate that the input dimension matches the total number of features
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input x must have {self.n_qubits * self.n_layers} elements.")

        # Iterate over each layer
        for layer in range(self.n_layers):
            # Determine the cyclic shift delta
            delta = layer if self.use_cyclic_shift else 0

            # Encode features using fixed R_y rotations
            for j in range(self.n_qubits):
                permuted_index = self.base_permutation[(j + delta) % self.n_qubits]
                global_feature_index = layer * self.n_qubits + permuted_index
                angle = np.pi * x[global_feature_index]
                qml.RY(phi=angle, wires=[j])

            # Apply full connectivity entanglement: CZ gate between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # Apply the post-entanglement identity residual connection (Identity gate on each qubit)
            for j in range(self.n_qubits):
                qml.Identity(wires=[j])
