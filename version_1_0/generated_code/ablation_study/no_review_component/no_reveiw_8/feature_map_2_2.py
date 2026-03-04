import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Enhanced Cyclic Distributed Feature Map V2
# This feature map pre-normalizes the 80-dimensional input, prepares a uniform superposition,
# and then encodes the features into the circuit over two cycles with swapped rotation axes.
# Cycle 1 assigns each feature (cyclically, via modulo) to a qubit and applies a rotation:
#    - For even-indexed features (i mod 2 == 0): RZ(pi * x_i)
#    - For odd-indexed features (i mod 2 == 1): RX(pi * x_i)
# After Cycle 1, a ring entanglement layer is applied using nearest-neighbor CNOT gates.
# Cycle 2 re-encodes the features with swapped axes:
#    - For even-indexed features: RX(pi * x_i) [swapped from RZ]
#    - For odd-indexed features: RZ(pi * x_i) [swapped from RX]
# Finally, a star entanglement layer entangles a designated central qubit (qubit 0) with all others.


class SeedFeatureMap(BaseFeatureMap):
    """Enhanced Cyclic Distributed Feature Map V2.

    This feature map implements the following steps:
      1. Pre-normalization: The input features (80-dimensional) are scaled by a normalization factor.
      2. State Preparation: Hadamard gates are applied to all qubits to create a uniform superposition.
      3. Cycle 1 Encoding: Each input feature x[i] is cyclically assigned to a qubit (i mod Q) and encoded using
         a rotation gate with angle = scale * x[i]. The rotation axis is chosen as RZ for even indices and RX for odd indices.
      4. Ring Entanglement: Nearest-neighbor CNOT gates (in a closed ring) are applied to promote local mixing.
      5. Cycle 2 Encoding: All input features are re-encoded with swapped rotation axes: RX for even indices and RZ for odd indices.
      6. Star Entanglement: A designated central qubit (qubit 0) is entangled with all other qubits via CNOT gates
         to capture global correlations.

    The input vector x must be 80-dimensional with each component in [0, 1].
    """

    def __init__(self, n_qubits: int, scale: float = np.pi, norm_factor: float = 1.0) -> None:
        """Initialize the Enhanced Cyclic Distributed Feature Map V2.

        Args:
            n_qubits (int): Number of qubits. The cyclic encoding assigns each of the 80 features to qubits based on modulo arithmetic.
            scale (float, optional): Scaling factor for rotation angles. Default is π.
            norm_factor (float, optional): Pre-normalization factor for the input features. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale
        self.norm_factor: float = norm_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Cyclic Distributed Feature Map V2.

        The circuit performs the following operations:
          1. Pre-normalization: Scale the input features.
          2. Apply Hadamard gates on all qubits to prepare a uniform superposition.
          3. Cycle 1 encoding: For each feature i (0 ≤ i < 80), assign qubit q = i mod n_qubits and apply:
                - RZ (with rotation angle = scale * x[i]) if i is even
                - RX (with rotation angle = scale * x[i]) if i is odd
          4. Ring entanglement: Apply CNOT gates between each qubit and its neighbor in a closed ring.
          5. Cycle 2 encoding: For each feature i, re-encode on qubit q = i mod n_qubits using swapped axes:
                - RX if i is even (swapping RZ from Cycle 1)
                - RZ if i is odd (swapping RX from Cycle 1)
          6. Star entanglement: Designate qubit 0 as the central qubit and apply CNOT gates from it to all other qubits.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Step 1: Pre-normalization - scale the input features
        x_scaled = self.norm_factor * x

        # Step 2: State Preparation - Apply Hadamard gates to all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 3: Cycle 1 Encoding
        # Each input feature x[i] is assigned to qubit (i mod n_qubits)
        # Use RZ for even indices and RX for odd indices
        for i in range(80):
            q = i % self.n_qubits
            angle = self.scale * x_scaled[i]
            if i % 2 == 0:
                qml.RZ(phi=angle, wires=[q])
            else:
                qml.RX(phi=angle, wires=[q])

        # Step 4: Ring Entanglement Layer - nearest-neighbor CNOTs in a closed ring
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 5: Cycle 2 Encoding with swapped rotation axes
        # For even indices, swap RZ to RX; for odd indices, swap RX to RZ
        for i in range(80):
            q = i % self.n_qubits
            angle = self.scale * x_scaled[i]
            if i % 2 == 0:
                qml.RX(phi=angle, wires=[q])
            else:
                qml.RZ(phi=angle, wires=[q])

        # Step 6: Star Entanglement Layer
        # Designate qubit 0 as the central qubit and entangle it with all other qubits using CNOT gates
        central = 0
        for q in range(self.n_qubits):
            if q != central:
                qml.CNOT(wires=[central, q])
