import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class LWH_EFMFeatureMap(BaseFeatureMap):
    """Layered Weighted Hybrid Entanglement Feature Map (LWH-EFM).

    This feature map partitions the 80-dimensional PCA-reduced input into 10 blocks (by default),
    each containing 8 features uniquely assigned to one qubit on a 10-qubit device. On each qubit,
    a predetermined cyclic sequence of fixed rotation gates encodes the features, with each rotation
    angle set to 2π times the normalized feature value. A weighted phase for each block is computed
    using fixed PCA eigenvalue-derived weights as follows:

        γ_j = 2π · Σ_(k=1)^(8) [w_(j,k) * x_(8(j-1)+k)]

    The first entanglement layer applies controlled-RZ (CRZ) gates arranged in a ring, linking
    each qubit to its immediate neighbor, with the phase set to γ_j. After a subsequent round of
    local rotational encoding, a second entanglement layer applies CRZ gates with skip connections
    (linking qubits two positions apart, modulo the device size) using the phase

        (γ_j + γ_(j+2)) / 2

    The overall circuit is given by:

        |Φ(x)⟩ = U_ent2 [ ⨂_(j=1)^(N) U_rot^(j) ] · U_ent1 [ ⨂_(j=1)^(N) U_rot^(j) ] |0⟩^(⊗N),

    where U_rot^(j) is the local rotation encoding on qubit j, implemented as a fixed cyclic sequence
    of rotations: RY, RX, RZ, RY, RX, RZ, RY, RX (for 8 features per block).
    """

    def __init__(self, n_qubits: int = 10, weights: np.ndarray = None) -> None:
        """Initialize the LWH-EFM feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
            weights (np.ndarray, optional): A fixed weight matrix of shape (n_qubits, block_size) derived
                from PCA eigenvalues. If None, defaults to equal weights of 1/block_size for each element.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Ensure the 80-dimensional input can be evenly partitioned among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("Number of qubits must evenly divide 80 (number of input features).")
        self.block_size: int = 80 // self.n_qubits

        # Initialize weights: if none provided, use equal weights (1/block_size) for each feature
        if weights is None:
            self.weights = np.full((self.n_qubits, self.block_size), 1.0 / self.block_size)
        else:
            if weights.shape != (self.n_qubits, self.block_size):
                raise ValueError(f"Weights array must have shape ({self.n_qubits}, {self.block_size}).")
            self.weights = weights

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the LWH-EFM feature map.

        The circuit consists of two rounds of local rotations separated by two entanglement layers.
        In the first round, each qubit encodes its assigned block of features using a fixed cyclic
        sequence of rotations (RY, RX, RZ, ...). A weighted phase γ_j is computed per qubit using the
        corresponding block and fixed weights. Then, a first entanglement layer applies CRZ gates
        between each qubit and its immediate neighbor (in a ring configuration) using γ_j.
        After a second round of the local rotations, a second entanglement layer applies CRZ gates with
        skip connections (linking qubit j with qubit j+2 modulo the device size) using the phase
        (γ_j + γ_(j+2)) / 2.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != self.n_qubits * self.block_size:
            raise ValueError(f"Input vector must be of length {self.n_qubits * self.block_size} (got {x.shape[0]}).")

        # First round: Local rotation encoding for each qubit and compute weighted phases
        gamma = []  # List to hold the weighted phase for each qubit
        for qubit in range(self.n_qubits):
            # Extract the block of features for the current qubit
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]

            # Apply a fixed cyclic sequence of rotation gates on the qubit
            # Sequence: RY, RX, RZ, RY, RX, RZ, ... (repeat based on block_size)
            for idx in range(self.block_size):
                angle = 2 * np.pi * block[idx]
                if idx % 3 == 0:
                    qml.RY(phi=angle, wires=qubit)
                elif idx % 3 == 1:
                    qml.RX(phi=angle, wires=qubit)
                else:  # idx % 3 == 2
                    qml.RZ(phi=angle, wires=qubit)

            # Compute the weighted phase γ_j = 2π * (w_{j,1}·x_1 + ... + w_{j,block_size}·x_block_size)
            gamma_j = 2 * np.pi * np.dot(self.weights[qubit], block)
            gamma.append(gamma_j)

        # First entanglement layer: CRZ gates between each qubit and its immediate neighbor (ring connection)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=gamma[qubit], wires=[qubit, next_qubit])

        # Second round: Repeat the local rotation encoding on each qubit
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]
            for idx in range(self.block_size):
                angle = 2 * np.pi * block[idx]
                if idx % 3 == 0:
                    qml.RY(phi=angle, wires=qubit)
                elif idx % 3 == 1:
                    qml.RX(phi=angle, wires=qubit)
                else:
                    qml.RZ(phi=angle, wires=qubit)

        # Second entanglement layer: CRZ gates with skip connections (linking qubit j with qubit j+2, cyclic)
        for qubit in range(self.n_qubits):
            target_qubit = (qubit + 2) % self.n_qubits
            phase = (gamma[qubit] + gamma[target_qubit]) / 2
            qml.CRZ(phi=phase, wires=[qubit, target_qubit])
