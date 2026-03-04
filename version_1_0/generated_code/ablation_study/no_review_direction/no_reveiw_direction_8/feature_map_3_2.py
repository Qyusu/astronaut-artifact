import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class GlobalPreEncodedHybridFeatureMap(BaseFeatureMap):
    """
    Global Pre-encoded Hybrid Feature Map with Adaptive Multipliers

    This feature map encodes an 80-dimensional input sample in two stages:
      1. Global Pre-encoding: For each qubit q, a RZ rotation is applied with an angle
         given by

             θ_q = (π/4) * Σ_{i=0}^{79} w_{q,i} x_i

         where the weights w_{q,i} come from a predetermined circulant matrix. This stage
         captures global features from the entire input vector.

      2. Encoding Cycles: The remaining features are encoded over multiple cycles using a
         modulo-based round-robin assignment. In each cycle j, for every qubit q, a rotation
         gate R_{a(j)} is applied with an angle

             angle = α_j * x_{cycle*n_qubits + q}

         where α_j is selected cyclically from the set {π, π/2, 3π/4, π/3} and the rotation gate
         cycles through {RZ, RX, RY}.

         After each rotation layer, a hybrid entanglement block is applied:
           - For odd-numbered cycles (1-indexed): fully connected entanglement (CNOTs between all pairs
             of qubits)
           - For even-numbered cycles (1-indexed): star-type entanglement with qubit 0 as the hub

    The overall unitary is given by

        U(x) = (⊗_{q=0}^{n_qubits-1} RZ(θ_q)) · (∏_{j=1}^{n_cycles} (E_j · U_rot^(j)(x)))

    where U_rot^(j)(x) encodes a disjoint block of features and E_j is the corresponding entanglement
    layer.
    
    Note: For an 80-dimensional input vector, it is assumed that n_cycles * n_qubits = 80. When run on a
          10-qubit simulator, n_cycles should be set to 8.
    """

    def __init__(self, n_qubits: int, n_cycles: int = 8, preencoding_factor: float = np.pi/4) -> None:
        """
        Initialize the Global Pre-encoded Hybrid Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_cycles * n_qubits must equal 80.
            n_cycles (int, optional): Number of encoding cycles for the latter stage. Default is 8.
            preencoding_factor (float, optional): Factor (π/4 by default) used in the global pre-encoding stage.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_cycles: int = n_cycles
        self.preencoding_factor: float = preencoding_factor

        # Ensure that the round-robin assignment is valid given an 80-dimensional input
        if self.n_cycles * self.n_qubits != 80:
            raise ValueError(f"n_cycles ({self.n_cycles}) * n_qubits ({self.n_qubits}) must equal 80 for a valid input dimension.")

        # Define the adaptive multipliers α_j from the set {π, π/2, 3π/4, π/3}
        self.alpha_list = [np.pi, np.pi/2, 3*np.pi/4, np.pi/3]

        # Define the rotation gates for the encoding cycles; these cycle through RZ, RX, and RY
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

        # Generate a predetermined circulant weight matrix for the global pre-encoding stage.
        # The matrix has shape (n_qubits, 80) and each row is a cyclic shift of the first row.
        # For example, we create a base row with values linearly spaced between 0.5 and 1.5.
        base_row = np.linspace(0.5, 1.5, 80)
        self.circulant_matrix = np.zeros((self.n_qubits, 80))
        shift_amount = 80 // self.n_qubits  # For n_qubits=10, shift_amount=8
        for q in range(self.n_qubits):
            self.circulant_matrix[q] = np.roll(base_row, shift=q * shift_amount)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Global Pre-encoded Hybrid Feature Map with Adaptive Multipliers.

        The circuit is constructed in two stages:
          1. Global Pre-encoding stage: Each qubit q undergoes a RZ rotation with an angle
             given by:

                 θ_q = (π/4) * Σ_{i=0}^{79} (w_{q,i} * x_i)

          2. Encoding cycles: For each cycle j, a rotation gate R_{a(j)} is applied on every qubit q with an angle
             computed as:

                 angle = α_j * x[cycle * n_qubits + q]

             where the rotation gate is chosen cyclically from {RZ, RX, RY} and α_j is selected cyclically
             from {π, π/2, 3π/4, π/3}.

             Immediately following each rotation layer, an entanglement layer is applied:
               - Odd-numbered cycles (1-indexed): Fully connected entanglement via CNOT gates on every pair of qubits.
               - Even-numbered cycles (1-indexed): Star-type entanglement using qubit 0 as the hub.

        Args:
            x (np.ndarray): 80-dimensional input data sample.
        """
        # Stage 1: Global Pre-encoding
        for q in range(self.n_qubits):
            # Compute the weighted sum over all 80 features using the circulant weight matrix for qubit q
            weighted_sum = np.dot(self.circulant_matrix[q], x)
            theta_q = self.preencoding_factor * weighted_sum
            qml.RZ(phi=theta_q, wires=[q])

        # Stage 2: Encoding Cycles
        for cycle in range(self.n_cycles):
            # Select the rotation gate for this cycle; rotate through RZ, RX, and RY
            rotation_gate = self.rotation_gates[cycle % len(self.rotation_gates)]
            # Select the adaptive multiplier for this cycle
            alpha = self.alpha_list[cycle % len(self.alpha_list)]

            # Apply the rotation layer for this cycle
            for q in range(self.n_qubits):
                feature_index = cycle * self.n_qubits + q  # Each cycle processes a unique block of features
                angle = alpha * x[feature_index]
                rotation_gate(phi=angle, wires=[q])

            # Apply the hybrid entanglement layer
            # For odd-numbered cycles (1-indexed): fully connected entanglement
            # For even-numbered cycles (1-indexed): star-type entanglement (qubit 0 as hub)
            if (cycle + 1) % 2 == 1:
                # Fully connected: Apply CNOT between every pair of qubits
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
            else:
                # Star-type: Qubit 0 is the hub
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])
