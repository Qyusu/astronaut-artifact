import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CompositeResidualEnhancedExtendedPermutationFeatureMap(BaseFeatureMap):
    """Composite Residual Enhanced Extended Permutation Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers (each acting on 10 qubits) and 
    applies a series of rotations, residual connections, and entanglement operations.

    For each layer:
      - A fixed permutation (cycling through four preset permutations) is used to map the 10 features to the 10 qubits.
      - In odd-numbered layers (1,3,5,7 in 1-indexing, i.e. layer index 0,2,4,6 in 0-indexing), each qubit
        is encoded using an R_y rotation with angle π*x, and no additional composite phase is applied.
      - In even-numbered layers (2,4,6,8 in 1-indexing, i.e. layer index 1,3,5,7 in 0-indexing), each qubit undergoes
        a composite rotation: first an R_x rotation with angle π*x, followed by an R_z rotation with a fixed angle (default π/6).
      - A fixed residual connection is added in every layer by applying an R_z rotation (default π/4) on every qubit
        after the encoding rotations.
      - Entanglement is then introduced:
          * In odd-numbered layers: full connectivity using Controlled-Z (CZ) gates between every pair of qubits.
          * In even-numbered layers: a star connectivity pattern where a central qubit (qubit 0) is entangled with all other qubits.

    The resulting circuit is given by:
        |Φ(x)⟩ = ∏ₗ₌₁⁸ [ U_ent^(l) · ( R_z(π/4) · ∏ⱼ₌₁¹⁰ ( R_β(l)(π·x_{qₗ(j)+10*(l-1)}) · C_γ(l) ) ) ] |0⟩^(⊗10),
    where for each layer l:
        β(l) = { y for odd layers, x for even layers }
        C_γ(l) = { Identity for odd layers, R_z(π/6) for even layers }
        qₗ(j) is determined by the cyclically applied fixed permutation from the set {P1, P2, P3, P4}.
        U_ent^(l) = { full connectivity CZ for odd layers, star connectivity (CZ between qubit 0 and others) for even layers }.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, composite_phase: float = np.pi/6, residual_angle: float = np.pi/4) -> None:
        """Initialize the Composite Residual Enhanced Extended Permutation Feature Map.

        Args:
            n_qubits (int): Number of qubits (the circuit will use 10 qubits by default).
            n_layers (int): Number of layers (default is 8, corresponding to 80 features in total).
            composite_phase (float): Fixed angle for the additional R_z rotation in even layers (default π/6).
            residual_angle (float): Fixed angle for the residual connection applied after encoding (default π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.composite_phase: float = composite_phase
        self.residual_angle: float = residual_angle

        # Define four fixed permutations for the extended permutation strategy
        # P1: Identity permutation
        p1 = list(range(self.n_qubits))
        # P2: Reversed order
        p2 = list(reversed(range(self.n_qubits)))
        # P3: Cyclic shift by 1
        p3 = [(i + 1) % self.n_qubits for i in range(self.n_qubits)]
        # P4: Cyclic shift by 2
        p4 = [(i + 2) % self.n_qubits for i in range(self.n_qubits)]
        self.permutations = [p1, p2, p3, p4]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Composite Residual Enhanced Extended Permutation Feature Map.

        The 80-dimensional input vector is divided into 8 layers, each operating on 10 qubits.
        For each layer:
          1. Select a fixed permutation from the cyclic set to map features to qubits.
          2. For each qubit, apply:
             - If the layer is odd-numbered (1-indexed; i.e. layer index 0,2,...):
                   an R_y rotation with angle π * feature_value.
             - If the layer is even-numbered (1-indexed; i.e. layer index 1,3,...):
                   an R_x rotation with angle π * feature_value, followed by an R_z rotation with angle composite_phase (π/6 by default).
          3. Apply a residual connection by performing an R_z rotation with angle residual_angle (π/4 by default) on every qubit.
          4. Introduce entanglement:
             - If the layer is odd-numbered (1-indexed): apply full connectivity CZ gates between every pair of qubits.
             - If the layer is even-numbered (1-indexed): apply a star connectivity pattern, entangling a central qubit (qubit 0) with all others.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each feature normalized to [0, 1].
        """
        
        # Loop over each layer
        for layer in range(self.n_layers):
            # Select the permutation for this layer using cyclic strategy
            permutation = self.permutations[layer % len(self.permutations)]

            # Apply the rotation block for each qubit in this layer
            for qubit in range(self.n_qubits):
                # Determine the feature index based on the layer and permutation
                feature_index = layer * self.n_qubits + permutation[qubit]
                feature_value = x[feature_index]
                angle = np.pi * feature_value

                # For odd-numbered layers (1-indexed: layer index 0,2,4,...)
                if layer % 2 == 0:
                    # Apply R_y rotation
                    qml.RY(phi=angle, wires=[qubit])
                    # In odd layers, the composite gate is identity (i.e., no additional R_z here)
                else:
                    # For even-numbered layers (1-indexed: layer index 1,3,5,...)
                    # Apply R_x rotation followed by a fixed R_z rotation (composite block)
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=self.composite_phase, wires=[qubit])

            # Apply the residual connection: an R_z rotation with fixed residual_angle on each qubit
            for qubit in range(self.n_qubits):
                qml.RZ(phi=self.residual_angle, wires=[qubit])

            # Entanglement stage
            if layer % 2 == 0:
                # For odd-numbered layers (1-indexed): full connectivity using CZ gates among all pairs of qubits
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
            else:
                # For even-numbered layers (1-indexed): star connectivity pattern
                # Entangle central qubit (qubit 0) with all other qubits
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
