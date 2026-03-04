import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Above are the default imports. DO NOT REMOVE THEM.
# New imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Non-overlapping Block Standardized Ladder Feature Map (Trial 4)

    This feature map divides an 80-dimensional PCA-reduced input into 10 non-overlapping blocks of 8 features each.
    Each block is encoded on a distinct qubit (in a 10-qubit simulator) using a fixed sequence of rotations:
    RX, RY, RZ, RX, RY, RZ, RX, RY. The rotation angles are computed as:
        angle = beta * 2π * (feature value),
    where beta is a global scaling factor. After the rotation layers, ladder entanglement is applied
    via sequential CNOT gates connecting adjacent qubits.

    The overall encoding unitary is given by:

        U(x) = (∏_{q=1}^{9} CNOT(q, q+1)) [⊗_{q=1}^{10} U_{R,q}(x)],

    where for each qubit q, 
        U_{R,q}(x) = RX(beta * 2π * x_{8(q-1)+1}) → RY(beta * 2π * x_{8(q-1)+2}) → RZ(beta * 2π * x_{8(q-1)+3}) →
                      RX(beta * 2π * x_{8(q-1)+4}) → RY(beta * 2π * x_{8(q-1)+5}) → RZ(beta * 2π * x_{8(q-1)+6}) →
                      RX(beta * 2π * x_{8(q-1)+7}) → RY(beta * 2π * x_{8(q-1)+8}).

    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, n_qubits: int, beta: float = 1.0) -> None:
        """Initialize the Non-overlapping Block Standardized Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this design, the simulator uses 10 qubits.
            beta (float, optional): Global scaling factor for rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta
        
        # Define the fixed rotation sequence for each qubit: RX, RY, RZ, RX, RY, RZ, RX, RY
        self.rotation_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Non-overlapping Block Standardized Ladder Feature Map (Trial 4).
        
        The 80-dimensional input is partitioned into 10 non-overlapping blocks of 8 features:
            For each qubit q (0-indexed): block = x[8*q : 8*q + 8]
        Each block is encoded on its respective qubit using the fixed rotation order:
            RX, RY, RZ, RX, RY, RZ, RX, RY
        with each rotation angle computed as: angle = beta * 2π * (feature value).
        
        After the rotations, a ladder entanglement is applied via sequential CNOT gates connecting
        qubits 0 through n_qubits-1.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Expected total number of features
        expected_features = 8 * self.n_qubits  # For 10 qubits, expected_features = 80
        
        # Pad with zeros if there are not enough features, or truncate if too many
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]
        
        # Encode each block of 8 features on the corresponding qubit
        for qubit in range(self.n_qubits):
            start_idx = 8 * qubit
            end_idx = start_idx + 8
            block = x[start_idx:end_idx]
            
            # Apply the fixed sequence of rotations on the qubit
            for idx, rotation_gate in enumerate(self.rotation_sequence):
                angle = self.beta * 2 * np.pi * block[idx]
                rotation_gate(phi=angle, wires=[qubit])
        
        # Ladder entanglement: apply CNOT gates sequentially between adjacent qubits
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
