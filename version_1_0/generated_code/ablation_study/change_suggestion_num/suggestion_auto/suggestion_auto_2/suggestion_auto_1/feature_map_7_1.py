import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Triple-Reuploading Ladder-Star-All-to-All Feature Map (Trial 7)

    This feature map partitions an 80-dimensional PCA-reduced input into 10 non-overlapping blocks of 8 features.
    Each block is encoded on a distinct qubit. The circuit is composed of the following sequential layers:
      
    1. U_R1(x): Initial encoding layer. For each qubit, apply eight sequential rotations in the order
       [RX, RY, RZ, RX, RY, RZ, RX, RY] with rotation angles given by β₍q₎ · 2π · x, where the
       scaling factor β₍q₎ is qubit-specific.

    2. U_E: Ladder entanglement layer. Applies CNOT gates sequentially from qubit 1 through qubit 10
       and completes the cycle with a CNOT from the last qubit back to the first, to enforce both local and
       global correlations.

    3. U_mix(x): First reuploading layer with inter-block linear mixing. For each qubit, the circuit
       applies eight rotations in the order [RZ, RX, RY, RZ, RX, RY, RZ, RX]. Each rotation angle is
       computed as β'₍q₎ · 2π · ( x + mixing ), where the mixing term is formed by adding a weighted contribution
       from the previous block’s first feature and the next block’s first feature. The mixing coefficients
       are α_prev and α_next respectively (with cyclic boundary conditions).

    4. U_R2(x): Second reuploading layer. For each qubit, eight rotations are applied in the order
       [RY, RZ, RX, RY, RZ, RX, RY, RZ] with rotation angles determined by β''₍q₎ · 2π · x (using the local block).

    5. U_all: All-to-all entanglement layer. Applies CNOT gates between every distinct pair of qubits
       (with the control qubit index less than the target qubit index) to enforce extensive global correlations.

    The overall unitary evolution is given by:
       U_total = U_all · U_R2(x) · U_mix(x) · U_E · U_R1(x),
    which yields the quantum kernel K(x,x') = |⟨0| U_total†(x') U_total(x) |0⟩|².
    All encoding parameters are fixed (non-trainable) and should be calibrated offline if needed.
    """

    def __init__(self, 
                 n_qubits: int,
                 beta_list: list = None,
                 beta_prime_list: list = None,
                 beta_double_list: list = None,
                 alpha_prev: float = 0.5,
                 alpha_next: float = 0.5) -> None:
        """
        Initialize the Triple-Reuploading Ladder-Star-All-to-All Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            beta_list (list, optional): Scaling factors for the initial encoding layer U_R1. Defaults to 1.0 for each qubit.
            beta_prime_list (list, optional): Scaling factors for the mixing reuploading layer U_mix. Defaults to 1.0 for each qubit.
            beta_double_list (list, optional): Scaling factors for the second reuploading layer U_R2. Defaults to 1.0 for each qubit.
            alpha_prev (float, optional): Mixing coefficient for the previous block's representative feature in U_mix. Defaults to 0.5.
            alpha_next (float, optional): Mixing coefficient for the next block's representative feature in U_mix. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set scaling factors for U_R1, U_mix, and U_R2 layers
        if beta_list is None:
            self.beta_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have length equal to n_qubits")
            self.beta_list = beta_list

        if beta_prime_list is None:
            self.beta_prime_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_prime_list) != n_qubits:
                raise ValueError("beta_prime_list must have length equal to n_qubits")
            self.beta_prime_list = beta_prime_list

        if beta_double_list is None:
            self.beta_double_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_double_list) != n_qubits:
                raise ValueError("beta_double_list must have length equal to n_qubits")
            self.beta_double_list = beta_double_list

        # Mixing coefficients for U_mix layer
        self.alpha_prev: float = alpha_prev
        self.alpha_next: float = alpha_next

        # Define rotation orders for the three data-encoding layers
        # U_R1 uses the order: [RX, RY, RZ, RX, RY, RZ, RX, RY]
        self.rotation_order_R1 = ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y']
        
        # U_mix uses the order: [RZ, RX, RY, RZ, RX, RY, RZ, RX]
        self.rotation_order_mix = ['z', 'x', 'y', 'z', 'x', 'y', 'z', 'x']
        
        # U_R2 uses the order: [RY, RZ, RX, RY, RZ, RX, RY, RZ]
        self.rotation_order_R2 = ['y', 'z', 'x', 'y', 'z', 'x', 'y', 'z']

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Triple-Reuploading Ladder-Star-All-to-All Feature Map (Trial 7).

        The circuit is constructed as follows:
          1. U_R1(x): For each qubit, apply eight sequential rotations using its block of 8 features.
          2. U_E: Ladder entanglement via sequential CNOTs (with a cyclic connection from the last to the first qubit).
          3. U_mix(x): First reuploading layer where each rotation angle includes an inter-block mixing term
             from the previous and next block's first features, using a different rotation order.
          4. U_R2(x): Second reuploading layer applying further rotations using the local block of features
             with a third rotation permutation.
          5. U_all: All-to-all entanglement connecting every pair of qubits via CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8  # For 10 qubits, expects 80 features

        # Ensure input dimension is as expected (pad with zeros or truncate if necessary)
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]

        # ----- Layer 1: U_R1 - Initial Encoding -----
        # Each qubit gets its corresponding block of 8 features
        for qubit in range(self.n_qubits):
            start_idx = qubit * 8
            block = x[start_idx:start_idx + 8]
            scaling = self.beta_list[qubit]
            for i in range(8):
                angle = scaling * 2 * np.pi * block[i]
                # Apply rotation according to the defined order for U_R1
                if self.rotation_order_R1[i] == 'x':
                    qml.RX(phi=angle, wires=[qubit])
                elif self.rotation_order_R1[i] == 'y':
                    qml.RY(phi=angle, wires=[qubit])
                elif self.rotation_order_R1[i] == 'z':
                    qml.RZ(phi=angle, wires=[qubit])

        # ----- Layer 2: U_E - Ladder Entanglement -----
        # Sequential CNOTs from qubit 0 to qubit n_qubits-1 and a final cyclic CNOT from last to first qubit
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # ----- Layer 3: U_mix - First Reuploading with Inter-Block Mixing -----
        for qubit in range(self.n_qubits):
            start_idx = qubit * 8
            block = x[start_idx:start_idx + 8]
            # Determine indices for previous and next blocks using cyclic boundary conditions
            prev_qubit = (qubit - 1) % self.n_qubits
            next_qubit = (qubit + 1) % self.n_qubits
            # Get the first feature from the previous and next blocks for mixing
            mix_term = self.alpha_prev * x[prev_qubit * 8] + self.alpha_next * x[next_qubit * 8]
            scaling_mix = self.beta_prime_list[qubit]
            for i in range(8):
                # Combine the local feature with the mixing term
                value = block[i] + mix_term
                angle = scaling_mix * 2 * np.pi * value
                # Apply rotation according to the defined order for U_mix
                if self.rotation_order_mix[i] == 'x':
                    qml.RX(phi=angle, wires=[qubit])
                elif self.rotation_order_mix[i] == 'y':
                    qml.RY(phi=angle, wires=[qubit])
                elif self.rotation_order_mix[i] == 'z':
                    qml.RZ(phi=angle, wires=[qubit])

        # ----- Layer 4: U_R2 - Second Reuploading Layer -----
        for qubit in range(self.n_qubits):
            start_idx = qubit * 8
            block = x[start_idx:start_idx + 8]
            scaling_r2 = self.beta_double_list[qubit]
            for i in range(8):
                angle = scaling_r2 * 2 * np.pi * block[i]
                # Apply rotation according to the defined order for U_R2
                if self.rotation_order_R2[i] == 'x':
                    qml.RX(phi=angle, wires=[qubit])
                elif self.rotation_order_R2[i] == 'y':
                    qml.RY(phi=angle, wires=[qubit])
                elif self.rotation_order_R2[i] == 'z':
                    qml.RZ(phi=angle, wires=[qubit])

        # ----- Layer 5: U_all - All-to-All Entanglement -----
        # Apply a CNOT gate between every pair of qubits (q < p) to ensure global correlations
        for q in range(self.n_qubits):
            for p in range(q + 1, self.n_qubits):
                qml.CNOT(wires=[q, p])
