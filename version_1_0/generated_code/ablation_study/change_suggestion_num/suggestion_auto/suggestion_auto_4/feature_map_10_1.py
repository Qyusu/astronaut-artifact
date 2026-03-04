import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedResidualPreEntanglementHybridFeatureMap(BaseFeatureMap):
    """Optimized Residual Pre-Entanglement Hybrid Feature Map.

    This feature map divides an 80-dimensional input into 8 sequential layers on a fixed 10-qubit system.
    In each layer, 10 features are encoded via non-trainable R_y rotations, with the rotation angle defined as
    π times the feature value. A cyclic permutation with a mild cyclic shift is employed to re-map features to
    qubits differently in each layer. The mapping is defined as:

        p(l, j) = base_permutation[(j + δ(l)) mod n_qubits]

    where δ(l) is a fixed mild cyclic shift for layer l (here chosen as δ(l) = l).

    Following the R_y encoding, a pre-entanglement residual skip connection is introduced by applying a fixed
    R_z rotation of π/16 to every qubit. Subsequently, entanglement is applied according to a hybrid connectivity
    pattern:
      - If the layer is odd (1-indexed), full connectivity is used by applying CZ gates between every pair of qubits.
      - If the layer is even (1-indexed), a chain connectivity is used by applying CZ gates sequentially between
        adjacent qubits.

    The overall circuit implements the following transformation:
        |Φ(x)⟩ = ∏ₗ₌₁⁸ [ U_ent^(l) · R_z(π/16) · ∏ⱼ₌₁¹⁰ R_y(π · x_{p(l,j)}) ] |0⟩^(⊗10)
    where U_ent^(l) is chosen based on the layer index.
    """
    
    def __init__(self,
                 n_qubits: int = 10,
                 n_layers: int = 8,
                 base_permutation: list = None) -> None:
        """Initialize the Optimized Residual Pre-Entanglement Hybrid Feature Map.

        Args:
            n_qubits (int): Number of qubits per layer. Default is 10.
            n_layers (int): Number of layers. Default is 8 (for a total of 80 features).
            base_permutation (list): A fixed base permutation used for feature re-mapping in each layer.
                                     If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Set the fixed base permutation; if not provided, use the identity permutation
        if base_permutation is None:
            self.base_permutation = list(range(n_qubits))
        else:
            if len(base_permutation) != n_qubits:
                raise ValueError(f"Length of base_permutation must equal n_qubits ({n_qubits}).")
            self.base_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Residual Pre-Entanglement Hybrid Feature Map.

        The 80-dimensional input vector is divided into n_layers groups of n_qubits features.
        In each layer, the following operations are applied:
          1. R_y Rotations: Each qubit is rotated by an angle of π times its corresponding input feature.
             The mapping from features to qubits is given by the cyclic permutation:
                 p(l, j) = base_permutation[(j + δ(l)) mod n_qubits], with δ(l) = l.
          2. Pre-entanglement Residual Skip: A fixed R_z rotation of π/16 is applied to each qubit to gently
             merge the previous layer's state.
          3. Hybrid Entanglement: 
             - For odd-numbered layers (1-indexed), full connectivity is applied by using CZ gates between every pair
               of qubits.
             - For even-numbered layers (1-indexed), chain connectivity is applied by using CZ gates sequentially
               between adjacent qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with features pre-normalized to an appropriate range.
        """
        
        # Loop over each layer
        for layer in range(self.n_layers):
            # Define a mild cyclic shift delta for the current layer
            delta = layer  # δ(l) = l
            
            # Apply R_y rotations with cyclic permutation mapping
            for j in range(self.n_qubits):
                # Compute the permuted index in the current layer
                permuted_index = self.base_permutation[(j + delta) % self.n_qubits]
                # Map to the global feature index
                global_feature_index = layer * self.n_qubits + permuted_index
                feature_value = x[global_feature_index]
                angle = np.pi * feature_value
                qml.RY(phi=angle, wires=[j])
            
            # Apply pre-entanglement residual skip connection using fixed R_z rotation
            for j in range(self.n_qubits):
                qml.RZ(phi=(np.pi / 16), wires=[j])
            
            # Determine entanglement connectivity based on layer parity (1-indexed)
            if (layer + 1) % 2 == 1:
                # Odd layer: apply full connectivity (CZ between every pair of qubits)
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
            else:
                # Even layer: apply chain connectivity (CZ between adjacent qubits)
                for j in range(self.n_qubits - 1):
                    qml.CZ(wires=[j, j + 1])
