import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Linear Mixing Reuploading with Ladder-Star Entanglement Feature Map (Trial 6)

    This feature map partitions an 80-dimensional PCA-reduced input into 10 independent blocks of 8 features each,
    where each block is encoded into a separate qubit. The circuit applies the following layers sequentially:
      
    1. U_R1(x): For each qubit, apply eight sequential rotations in the order
       [RX, RY, RZ, RX, RY, RZ, RX, RY] with rotation angles given by β_q * 2π * x, where x are the features
       belonging to the respective block.

    2. U_E: Ladder entanglement with cyclic connection. A sequence of CNOT gates from qubit 1 to qubit 10
       with an extra cyclic CNOT from the last qubit back to the first.

    3. U_R2(x): A reuploading layer in which the rotation angles are computed as a linear combination of the local
       block’s feature and a weighted component (λ) from the adjacent block’s representative feature (the first
       feature of the previous block). For the first block, only the local features are used.
       The same rotation order [RX, RY, RZ, RX, RY, RZ, RX, RY] is used, with scaling factors β'_q.

    4. U_global: A hybrid global entanglement layer combining a ladder of sequential CNOTs with additional star-like
       entanglers from a central qubit (qubit 1) to all other qubits.

    The overall unitary is defined as:
       U_total = U_global · U_R2(x) · U_E · U_R1(x)
    yielding the kernel: K(x,x') = |⟨0| U_total†(x') U_total(x) |0⟩|².
    This encoding is non-trainable with fixed parameters, acting as an intrinsic regularizer.
    """

    def __init__(self, n_qubits: int, beta_list: list = None, beta_prime_list: list = None, lmbda: float = 0.5) -> None:
        """
        Initialize the Linear Mixing Reuploading with Ladder-Star Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): List of scaling factors β for the first encoding layer U_R1. Defaults to 1.0 for each qubit.
            beta_prime_list (list, optional): List of scaling factors β' for the reuploading layer U_R2. Defaults to 1.0 for each qubit.
            lmbda (float, optional): Fixed mixing parameter (λ) that weights the adjacent block's representative feature in U_R2. Defaults to 0.5.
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

        # Fixed mixing parameter for U_R2 that weights the adjacent block's representative feature
        self.lmbda: float = lmbda

        # Define the rotation order for both U_R1 and U_R2 layers
        # Using the order: [RX, RY, RZ, RX, RY, RZ, RX, RY]
        self.rotation_order = ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y']

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Linear Mixing Reuploading with Ladder-Star Entanglement Feature Map (Trial 6).

        The circuit applies the following sequence:
          1. U_R1(x): Local encoding via sequential rotations on each qubit using its corresponding block of 8 features.
          2. U_E: Ladder entanglement with cyclic CNOT connecting the last qubit to the first.
          3. U_R2(x): Reuploading layer that applies rotations using a linear combination of local features and the first feature
             of the previous block (weighted by λ); the first block uses only its own features.
          4. U_global: Global entanglement combining a ladder of CNOTs with additional star connections from qubit 1 to others.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8  # For 10 qubits, this equals 80

        # Ensure the input vector has the correct dimension; pad with zeros or truncate if needed
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]

        # ----- Layer 1: U_R1 - Initial encoding on each qubit -----
        for qubit in range(self.n_qubits):
            start_idx = qubit * 8
            block = x[start_idx:start_idx + 8]
            scaling = self.beta_list[qubit]
            for i in range(8):
                angle = scaling * 2 * np.pi * block[i]
                # Apply rotation based on the specified order
                if self.rotation_order[i] == 'x':
                    qml.RX(phi=angle, wires=[qubit])
                elif self.rotation_order[i] == 'y':
                    qml.RY(phi=angle, wires=[qubit])
                elif self.rotation_order[i] == 'z':
                    qml.RZ(phi=angle, wires=[qubit])

        # ----- Layer 2: U_E - Ladder entanglement with cyclic connection -----
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # ----- Layer 3: U_R2 - Reuploading layer with inter-block linear mixing -----
        for qubit in range(self.n_qubits):
            start_idx = qubit * 8
            block = x[start_idx:start_idx + 8]
            scaling_prime = self.beta_prime_list[qubit]
            # For qubits other than the first, add a mixing component from the previous block's first feature
            if qubit == 0:
                mix = 0.0
            else:
                # Previous block's first feature is at index: 8*(qubit-1)
                mix = self.lmbda * x[8 * (qubit - 1)]
            for i in range(8):
                # Compute the new angle: local feature plus mixing term
                value = block[i] + mix
                angle = scaling_prime * 2 * np.pi * value
                if self.rotation_order[i] == 'x':
                    qml.RX(phi=angle, wires=[qubit])
                elif self.rotation_order[i] == 'y':
                    qml.RY(phi=angle, wires=[qubit])
                elif self.rotation_order[i] == 'z':
                    qml.RZ(phi=angle, wires=[qubit])

        # ----- Layer 4: U_global - Hybrid global entanglement layer -----
        # First, a ladder of sequential CNOTs
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        # Then, star-like entanglement from the first (central) qubit to all other qubits
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[0, qubit])
