import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Reuploading Global Star Feature Map (Trial 6)

    This feature map partitions an 80-dimensional PCA-reduced input into 10 non-overlapping blocks
    of 8 features each. The circuit is composed of four layers:
      1. U_R1(x): For each qubit, an initial encoding layer applies 8 sequential rotations in the order
         [RX, RY, RZ, RX, RY, RZ, RX, RY] with angles computed as β_q · 2π · x, where β_q is a
         qubit-specific scaling factor.
      2. U_E: A ladder entanglement layer applies sequential CNOT gates (from qubit 1 to 10) with an
         additional cyclic CNOT from qubit 10 back to qubit 1.
      3. U_R2(x): A reuploading layer re-encodes the input using an alternate rotation order
         [RZ, RX, RY, RZ, RX, RY, RZ, RX]. For qubits beyond the first, each rotation angle is computed as
             β'_q · 2π · (x + α · (1/8) * sum(previous block)),
         while the first qubit uses only its own features.
      4. U_star: A global star entanglement layer connects the first (central) qubit to all other qubits via
         CNOT gates to propagate global correlations.

    The final kernel is defined as:
         K(x,x') = |⟨0| U_star · U_R2(x) · U_E · U_R1(x) |0⟩|²
    and the encoding is fully non-trainable.
    """

    def __init__(self, n_qubits: int, beta_list: list = None, beta_prime_list: list = None, alpha: float = 0.5) -> None:
        """
        Initialize the Reuploading Global Star Feature Map (Trial 6).

        Args:
            n_qubits (int): Number of qubits. For this design, the 80-dimensional input assumes 10 qubits.
            beta_list (list, optional): List of qubit-specific scaling factors for U_R1. Defaults to 1.0 for all qubits.
            beta_prime_list (list, optional): List of qubit-specific scaling factors for U_R2. Defaults to 1.0 for all qubits.
            alpha (float, optional): Fixed mixing parameter for inter-block feature averaging in U_R2. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set scaling factors for the first encoding layer U_R1
        if beta_list is None:
            self.beta_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have length equal to n_qubits")
            self.beta_list = beta_list
        
        # Set scaling factors for the reuploading layer U_R2
        if beta_prime_list is None:
            self.beta_prime_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_prime_list) != n_qubits:
                raise ValueError("beta_prime_list must have length equal to n_qubits")
            self.beta_prime_list = beta_prime_list
        
        # Set the inter-block mixing parameter
        self.alpha: float = alpha
        
        # Define rotation orders for the two encoding layers
        # U_R1 rotation order: [RX, RY, RZ, RX, RY, RZ, RX, RY]
        self.rotation_order_R1 = ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y']
        # U_R2 rotation order: [RZ, RX, RY, RZ, RX, RY, RZ, RX]
        self.rotation_order_R2 = ['z', 'x', 'y', 'z', 'x', 'y', 'z', 'x']
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Reuploading Global Star Feature Map (Trial 6).

        The circuit executes the following layers in sequence:
          1. U_R1(x): Local encoding via sequential rotations on each qubit using its assigned block of 8 features.
          2. U_E: Ladder entanglement using sequential CNOTs (with a cyclic connection from the last to the first qubit).
          3. U_R2(x): Data reuploading with an alternate rotation order and inter-block mixing for qubits > 1.
          4. U_star: Global star entanglement connecting the first (central) qubit to all other qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8  # For 10 qubits, expected_features = 80
        
        # Ensure the input vector has the correct dimension; pad with zeros or truncate if necessary
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]
        
        # Layer 1: U_R1 - Initial encoding on each qubit
        for qubit in range(self.n_qubits):
            start_idx = qubit * 8
            block = x[start_idx:start_idx + 8]
            scaling = self.beta_list[qubit]
            for i in range(8):
                angle = scaling * 2 * np.pi * block[i]
                # Use the rotation order for U_R1: [RX, RY, RZ, RX, RY, RZ, RX, RY]
                if self.rotation_order_R1[i] == 'x':
                    qml.RX(phi=angle, wires=[qubit])
                elif self.rotation_order_R1[i] == 'y':
                    qml.RY(phi=angle, wires=[qubit])
                elif self.rotation_order_R1[i] == 'z':
                    qml.RZ(phi=angle, wires=[qubit])
        
        # Layer 2: U_E - Ladder entanglement: sequential CNOTs plus a cyclic connection
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Layer 3: U_R2 - Data reuploading layer with inter-block mixing
        for qubit in range(self.n_qubits):
            start_idx = qubit * 8
            block = x[start_idx:start_idx + 8]
            scaling_prime = self.beta_prime_list[qubit]
            # For qubits > 0, compute the weighted average of the previous block
            if qubit > 0:
                prev_start = (qubit - 1) * 8
                prev_block = x[prev_start:prev_start + 8]
                avg_prev = np.sum(prev_block) / 8.0
            for i in range(8):
                # For the first qubit, use its own feature; for others, add the mixing term from the previous block
                value = block[i] if qubit == 0 else block[i] + self.alpha * avg_prev
                angle = scaling_prime * 2 * np.pi * value
                # Use the rotation order for U_R2: [RZ, RX, RY, RZ, RX, RY, RZ, RX]
                if self.rotation_order_R2[i] == 'x':
                    qml.RX(phi=angle, wires=[qubit])
                elif self.rotation_order_R2[i] == 'y':
                    qml.RY(phi=angle, wires=[qubit])
                elif self.rotation_order_R2[i] == 'z':
                    qml.RZ(phi=angle, wires=[qubit])
        
        # Layer 4: U_star - Global star entanglement: connect the first (central) qubit to all other qubits
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[0, qubit])
