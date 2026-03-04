import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedPermutationEnhancedTwoLayerFeatureMap(BaseFeatureMap):
    """
    Simplified Permutation-Enhanced Two-Layer Feature Map with 1.15π Scaling and Single Intermediate Ring Entanglement.
    
    This feature map applies a fixed permutation to the 80 normalized PCA features, reordering them based
    on classical metrics. The permuted features are divided into two groups of 40. In the first encoding layer,
    each qubit (using a modulo mapping) applies a cyclic rotation sequence (Rz, Rx, Ry) with angles computed as
    1.15π times the feature values. An intermediate ring entanglement (using CNOT gates to connect each qubit with
    its neighbor) is then applied to mix phase information. The second layer uses the remaining 40 features, assigned
    via an offset modulo mapping (with offset = Q/2), and the same cyclic rotation order and scaling factor are used.
    A final ring entanglement consolidates the quantum state.
    
    Overall unitary structure:
      U(x) = U_ent^(final) ( ⨂[q] U_q^(2)(x) ) · U_ent^(int) ( ⨂[q] U_q^(1)(x) )

    Note:
      - This implementation assumes the input feature vector is of length 80.
      - Each layer uses exactly 40 features; therefore, 40 must be divisible by the number of qubits (Q).
      - The rotation sequence is determined by the modulo of the rotation index with 3.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, scaling: float = 1.15 * np.pi) -> None:
        """Initialize the simplified permutation-enhanced two-layer feature map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit.
            total_features (int, optional): Total number of features (default is 80).
            scaling (float, optional): Scaling factor for rotation angles (default is 1.15π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.scaling: float = scaling

        # Each layer uses 40 features; ensure 40 is evenly divisible by n_qubits
        if 40 % self.n_qubits != 0:
            raise ValueError("Each layer's 40 features must be evenly divisible by the number of qubits.")

        # Number of rotations per qubit per layer
        self.n_rotations: int = 40 // self.n_qubits

        # Offset for layer 2 assignment (O = Q/2)
        self.offset: int = self.n_qubits // 2

        # Define a fixed permutation for the 80 features based on offline classical analysis.
        # For demonstration, an interleaving of even and odd indices is used.
        self.permutation: np.ndarray = np.concatenate((np.arange(0, total_features, 2),
                                                         np.arange(1, total_features, 2)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit representing the two-layer feature map with ring entanglement.
        
        Steps:
          1. Layer 1 Encoding:
             - For each qubit q and each rotation r in {0, ..., n_rotations-1}, apply a cyclic rotation gate.
             - The rotation angles are computed as 1.15π * x, with feature indices determined by a modulo mapping
               on the first 40 permuted features.
          2. Intermediate Ring Entanglement:
             - Apply CNOT gates in a ring structure connecting each qubit to its neighbor.
          3. Layer 2 Encoding:
             - For each qubit, apply rotations using the remaining 40 features with an offset modulo mapping (offset = Q/2).
          4. Final Ring Entanglement:
             - Apply another ring of CNOT gates to consolidate the quantum state.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features.")

        # Apply the fixed permutation to the input features
        x_permuted = x[self.permutation]

        # --------- Layer 1 Encoding ---------
        # For each qubit, using features from indices 0 to 39 (post permutation)
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Calculate feature index for this rotation (0-indexed)
                feature_index = qubit + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]

                # Apply rotations in cyclic order: Rz, Rx, Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # --------- Intermediate Ring Entanglement ---------
        # Apply a ring of CNOT gates connecting each qubit with its neighbor
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # --------- Layer 2 Encoding ---------
        # For each qubit, encode using the remaining 40 features (indices 40 to 79) with an offset mapping
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations):
                # Compute the feature index for layer 2 using offset mapping
                # Formula: ((q + Q/2) mod Q) + 40 + r * Q
                feature_index = ((qubit + self.offset) % self.n_qubits) + 40 + r * self.n_qubits
                angle = self.scaling * x_permuted[feature_index]

                # Apply cyclic rotations in the order: Rz, Rx, Ry
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # --------- Final Ring Entanglement ---------
        # Apply another ring of CNOT gates to consolidate the quantum state
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
