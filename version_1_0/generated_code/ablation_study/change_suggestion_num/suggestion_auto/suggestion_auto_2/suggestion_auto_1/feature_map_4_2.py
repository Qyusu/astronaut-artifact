import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Above are the default imports. DO NOT REMOVE THEM.
# New imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Non-overlapping Block Feature Map with Shifted Pairwise Entanglement (Trial 4)

    This feature map divides the 80-dimensional PCA-reduced input into 10 non-overlapping blocks,
    each containing 8 features that are encoded on a dedicated qubit. For each qubit, a fixed sequence
    of eight rotations is applied in the following order:
        RX, RY, RZ, RX, RY, RZ, RX, RY
    Each rotation angle is computed as:
        angle = beta * 2π * (normalized feature value),
    where beta is a global scaling factor.

    After encoding, a shifted pairwise entanglement layer is applied by performing CNOT gates between
    qubit pairs (2,3), (4,5), (6,7), and (8,9) – which, using 0-indexed wires, correspond to
    pairs (1,2), (3,4), (5,6) and (7,8). Optionally, a cyclic entanglement can be added by applying a
    CNOT gate between the last qubit (qubit 10) and the first qubit (qubit 1), corresponding to wires
    (9, 0) in 0-indexed notation. This optional entangler aims to further capture cross-block correlations.

    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, n_qubits: int, beta: float = 1.0, cyclic: bool = False) -> None:
        """Initialize the Non-overlapping Block Feature Map with Shifted Pairwise Entanglement.

        Args:
            n_qubits (int): Number of qubits. For this design, it should be 10.
            beta (float, optional): Global scaling factor for rotation angles. Defaults to 1.0.
            cyclic (bool, optional): Whether to add cyclic entanglement between the last and first qubit.
                                     Defaults to False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta
        self.cyclic: bool = cyclic
        
        # Define the fixed rotation sequence for each qubit: RX, RY, RZ, RX, RY, RZ, RX, RY
        self.rotation_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Non-overlapping Block Feature Map with Shifted Pairwise Entanglement (Trial 4).

        The 80-dimensional input is partitioned into 10 non-overlapping blocks of 8 features each. Each block is
        mapped to a distinct qubit, where the following rotation sequence is applied:
            RX, RY, RZ, RX, RY, RZ, RX, RY
        with each rotation angle given by:
            angle = beta * 2π * (feature value).

        After encoding the features, a shifted pairwise entanglement is applied via CNOT gates between the following
        qubit pairs (using 0-indexed wires):
            (1,2), (3,4), (5,6), and (7,8),
        corresponding to qubit numbers (2,3), (4,5), (6,7), and (8,9) in 1-indexed notation.
        If cyclic entanglement is enabled, an additional CNOT gate is applied between the last qubit and the first
        qubit (i.e., wires [n_qubits-1, 0]).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Determine the expected number of features
        expected_features = 8 * self.n_qubits  # For 10 qubits, expected_features = 80
        
        # If the input does not have exactly 80 features, pad with zeros or truncate as necessary
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]
        
        # Encode each block of 8 features on its designated qubit
        for qubit in range(self.n_qubits):
            start_idx = 8 * qubit
            block = x[start_idx:start_idx + 8]
            for idx, rotation_gate in enumerate(self.rotation_sequence):
                angle = self.beta * 2 * np.pi * block[idx]
                rotation_gate(phi=angle, wires=[qubit])
        
        # Apply shifted pairwise entanglement via CNOT gates
        # Mapping from 1-indexed pairs (2,3), (4,5), (6,7), (8,9) to 0-indexed pairs: (1,2), (3,4), (5,6), (7,8)
        entangler_pairs = [[1, 2], [3, 4], [5, 6], [7, 8]]
        for pair in entangler_pairs:
            qml.CNOT(wires=pair)
        
        # Optionally, add cyclic entanglement between the last qubit and the first qubit (0-indexed: (n_qubits-1, 0))
        if self.cyclic:
            qml.CNOT(wires=[self.n_qubits - 1, 0])
