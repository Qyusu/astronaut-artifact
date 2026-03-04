import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class WeightedResidualAndAlternatingEntanglementFeatureMap(BaseFeatureMap):
    """Weighted Residual & Alternating Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers (each using 10 qubits)
    and applies a fixed non-trainable encoding followed by a weighted residual connection and an alternating
    entanglement scheme. In odd-numbered layers (1st, 3rd, etc.), each qubit is encoded via an R_y rotation
    with an angle of π·x, while in even-numbered layers (2nd, 4th, etc.) the R_x rotation is employed.
    Immediately after encoding, a weighted residual connection is introduced via an R_z rotation with a
    fixed angle (default π/4) on every qubit. The entanglement stage is then applied using a full connectivity
    topology (all-to-all CZ gates) in odd layers and a sequential chain connectivity (CZ gates between
    neighboring qubits) in even layers. Moreover, an extended cyclic permutation strategy is used to map
    the 10 features onto the 10 qubits in each layer, cycling through four distinct fixed permutations.

    The circuit implements the operation:
        |Φ(x)⟩ = ∏ₗ₌₁⁸ [ U_ent^(l) · ( R_z(π/4) · ∏ⱼ₌₁¹⁰ R₍α(l)₎(π · x₍pₗ(j)+10*(l-1)₎) ) ] |0⟩^(⊗10),
    where α(l) = { y if l is odd, x if l is even } and U_ent^(l) is full connectivity (for odd layers) or
    sequential chain (for even layers), and pₗ(j) is chosen from a cyclically repeating set of four fixed permutations.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, residual_angle: float = np.pi/4) -> None:
        """Initialize the Weighted Residual & Alternating Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10).
            n_layers (int): Number of layers (default is 8, corresponding to 80 features).
            residual_angle (float): Fixed angle for the weighted residual connection (default π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.residual_angle: float = residual_angle

        # Define four distinct fixed permutations for the extended cyclic permutation strategy.
        p1 = list(range(self.n_qubits))
        p2 = list(reversed(range(self.n_qubits)))
        p3 = [(i + 1) % self.n_qubits for i in range(self.n_qubits)]
        p4 = [(i + 2) % self.n_qubits for i in range(self.n_qubits)]
        self.permutations = [p1, p2, p3, p4]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Weighted Residual & Alternating Entanglement Feature Map.

        The 80-dimensional input vector is divided into 8 layers of 10 features each. For each layer:
          1. Determine a fixed permutation from a cyclic sequence to map the 10 features to the 10 qubits.
          2. Encode each feature using a rotation gate:
             - For odd-numbered layers (1st, 3rd, …; corresponding to even index): use R_y with angle π·x.
             - For even-numbered layers (2nd, 4th, …; corresponding to odd index): use R_x with angle π·x.
          3. Apply a fixed weighted residual connection via an R_z gate with a constant angle (default π/4) on
             every qubit.
          4. Implement an alternating entanglement stage:
             - For odd-numbered layers: apply CZ gates between every pair of qubits (full connectivity).
             - For even-numbered layers: apply CZ gates in a sequential chain (between qubit j and j+1).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each feature in the range [0, 1].
        """
        
        # Loop over each of the 8 layers
        for layer in range(self.n_layers):
            # Select the permutation for the current layer from the cyclic sequence
            permutation = self.permutations[layer % len(self.permutations)]
            
            # Apply encoding rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                # Determine the corresponding feature index based on the layer and the permutation
                feature_index = layer * self.n_qubits + permutation[qubit]
                feature_value = x[feature_index]
                angle = np.pi * feature_value
                
                # Use R_y for odd-numbered layers (1-indexed) and R_x for even-numbered layers
                if layer % 2 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply the fixed weighted residual connection via an R_z rotation on each qubit
            for qubit in range(self.n_qubits):
                qml.RZ(phi=self.residual_angle, wires=[qubit])
            
            # Apply the entanglement stage with alternating topologies
            if layer % 2 == 0:
                # Odd-numbered layer (1-indexed): full connectivity using CZ gates between every pair of qubits
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
            else:
                # Even-numbered layer (1-indexed): sequential chain connectivity (CZ between qubit j and j+1)
                for j in range(self.n_qubits - 1):
                    qml.CZ(wires=[j, j + 1])
