import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Above are the default imports. DO NOT REMOVE THEM.
# New imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Overlapping Block Feature Map with Hybrid Entanglement (Trial 3)

    In this feature map, an 80-dimensional PCA-reduced input is partitioned using a sliding window
    that assigns overlapping blocks of 16 features to 10 qubits with a stride of 8. Each qubit
    undergoes a cyclic series of 16 rotation gates in a repeating non-commuting order (RX, RY, RZ).
    The rotation angle for each gate is given by β_i · 2π times the corresponding normalized
    feature value, where β_i is a fixed scaling factor for qubit i. 

    After the local rotations, a three-stage hybrid entanglement layer is applied:
      1. Stage 1: Pairwise CNOT gates on odd-indexed (1-indexed) qubits, i.e. qubit pairs (0,1), (2,3), ...
      2. Stage 2: Ladder (adjacent) entanglement using CNOT gates on all sequential qubits.
      3. Stage 3: Checkerboard entanglement using CZ gates on selected pairs.

    Note:
        - The sliding window is defined with a window size of 16 and a stride of 8. This means that the
          expected number of features is: expected_length = stride * (n_qubits - 1) + window_size.
          For n_qubits = 10, expected_length = 8*(10-1) + 16 = 88. 
        - If the input vector has fewer features than required, it will be padded with zeros at the end.
        - The rotation gate order on each qubit cycles through [RX, RY, RZ].

    Args:
        BaseFeatureMap: Base feature map class.
    """

    def __init__(self, n_qubits: int, betas: np.ndarray = None) -> None:
        """Initialize the Overlapping Block Feature Map with Hybrid Entanglement.
        
        Args:
            n_qubits (int): Number of qubits. For this design, the simulator uses 10 qubits.
            betas (np.ndarray, optional): A 1D array of scaling factors for each qubit (β_i). If not provided,
                                          an array of ones is used. The length of betas must match n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # If betas are not provided, use an array of ones
        if betas is None:
            self.betas = np.ones(n_qubits)
        else:
            if len(betas) != n_qubits:
                raise ValueError(f"Length of betas ({len(betas)}) must match n_qubits ({n_qubits}).")
            self.betas = betas

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Overlapping Block Feature Map with Hybrid Entanglement.
        
        The 80-dimensional input is partitioned into overlapping blocks using a sliding window.
        Each qubit gets a block of 16 features (with a stride of 8 between consecutive qubits).
        On each qubit a cyclic series of 16 rotations (cycling through RX, RY, RZ) is applied.
        The rotation angle for each gate is computed as: angle = β_i * 2π * feature_value.
        
        After encoding the features locally, three stages of entanglement are applied:
          Stage 1: Apply CNOT gates on qubit pairs (0,1), (2,3), (4,5), (6,7), (8,9).
          Stage 2: Apply CNOT gates ladder-wise on adjacent qubits: (0,1), (1,2), ..., (8,9).
          Stage 3: Apply CZ gates in a checkerboard pattern on qubit pairs (0,2), (2,4), (4,6), (6,8).
        
        If the provided input vector has fewer features than required, it is padded with zeros at the end.
        
        Args:
            x (np.ndarray): Input feature vector. Expected to be 80-dimensional, although the encoding
                            requires an effective length of (stride*(n_qubits-1) + 16).
        """
        # Define sliding window parameters
        window_size = 16
        stride = 8
        required_length = stride * (self.n_qubits - 1) + window_size  # For 10 qubits, this is 88

        # If the input vector is shorter than required, pad with zeros; if longer, truncate
        if x.shape[0] < required_length:
            pad_length = required_length - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > required_length:
            x = x[:required_length]

        # Define the cyclic rotation gate order
        rotation_gates = [qml.RX, qml.RY, qml.RZ]

        # Apply local rotations on each qubit using the overlapping block extracted by the sliding window
        for qubit in range(self.n_qubits):
            start_idx = qubit * stride
            end_idx = start_idx + window_size
            block = x[start_idx:end_idx]
            # Apply 16 rotations on this qubit in a cyclic order
            for j in range(window_size):
                # Calculate the rotation angle for this feature
                angle = self.betas[qubit] * 2 * np.pi * block[j]
                # Select the rotation gate in a cyclic manner
                gate = rotation_gates[j % len(rotation_gates)]
                gate(phi=angle, wires=[qubit])

        # Hybrid entanglement layer
        
        # Stage 1: Pairwise CNOT gates on odd-indexed qubits (1-indexed scheme), i.e., qubit pairs (0,1), (2,3), (4,5), (6,7), (8,9)
        for qubit in range(0, self.n_qubits, 2):
            if qubit + 1 < self.n_qubits:
                qml.CNOT(wires=[qubit, qubit + 1])

        # Stage 2: Ladder entanglement: Apply CNOT gates on all adjacent qubits
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])

        # Stage 3: Checkerboard entanglement using CZ gates on pairs (0,2), (2,4), (4,6), (6,8)
        for qubit in [0, 2, 4, 6]:
            if qubit + 2 < self.n_qubits:
                qml.CZ(wires=[qubit, qubit + 2])
