import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedHadamardMixerEncodingMap(BaseFeatureMap):
    """
    Optimized Hadamard Mixer Encoding Map feature map.

    This feature map implements the following steps:
      1. Each qubit is first initialized to a balanced superposition via the Hadamard gate.
      2. The 80-dimensional input vector, assumed to be normalized to [0, 1], is partitioned into non-overlapping subsets.
         In particular, with 10 qubits the input is divided into 10 subsets each of length 8. For qubit j (0-indexed), its
         8 features are given by x[8 * j] ... x[8 * j + 7].
      3. For every feature in a qubit:
             - Apply an RY rotation with angle (π/4)·x_i
             - Follow immediately by an RZ rotation with angle (π/3)·x_i
      4. A full mixer entanglement layer is then applied by placing controlled-phase (ControlledPhaseShift) gates
         between every pair of distinct qubits, thereby establishing global correlations.

    Hyperparameters:
      mixer_phase (float): The phase angle used in the full mixer entanglement layer's controlled-phase gates.
                             Default value is π/4.
    """

    def __init__(self, n_qubits: int, mixer_phase: float = np.pi / 4) -> None:
        """Initialize the Optimized Hadamard Mixer Encoding Map feature map.

        Args:
            n_qubits (int): Number of qubits (for the given problem, typically 10).
            mixer_phase (float, optional): Phase angle for the controlled-phase gates in the full mixer entanglement layer.
                                           Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.mixer_phase: float = mixer_phase
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Hadamard Mixer Encoding Map.
        
        Steps:
          1. For each qubit, apply a Hadamard gate to create an equal superposition.
          2. Partition the 80-dimensional input into non-overlapping segments of size 8. For qubit j (0-indexed),
             the features are taken as x[8*j] to x[8*j+7].
          3. For each feature in qubit j, apply an RY rotation with angle (π/4)*x followed by an RZ rotation with
             angle (π/3)*x.
          4. Apply a full mixer entanglement layer by using controlled-phase gates between every pair of qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Determine the number of features per qubit (assumes 80 is divisible by n_qubits)
        features_per_qubit: int = 80 // self.n_qubits
        
        # Step 1 & 2: Initialization and local encoding per qubit
        for qubit in range(self.n_qubits):
            # Apply Hadamard gate to put the qubit in equal superposition
            qml.Hadamard(wires=[qubit])
            
            # Get the slice of features for this qubit
            start_index: int = qubit * features_per_qubit
            end_index: int = start_index + features_per_qubit
            
            for feature_index in range(start_index, end_index):
                value: float = x[feature_index]
                
                # Apply RY rotation with angle (π/4) * value
                qml.RY(phi=(np.pi / 4) * value, wires=[qubit])
                
                # Apply RZ rotation with angle (π/3) * value
                qml.RZ(phi=(np.pi / 3) * value, wires=[qubit])
        
        # Step 3: Full mixer entanglement layer using controlled-phase gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.mixer_phase, wires=[i, j])
