import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed

class EnhancedCrossGroupRYFeatureMap(BaseFeatureMap):
    """
    Enhanced Cross-Group RY Feature Map.
    
    This feature map encodes an 80-dimensional input (e.g., PCA features from MNIST) into a quantum circuit designed for 10 qubits.
    The 80 features are divided into 8 sequential groups of 10. For each group (layer):
      1. Each qubit is rotated around the Y axis by an angle π*x, where x is the corresponding feature value.
      2. A cyclic ring entanglement is applied by performing CZ gates between adjacent qubits in a ring topology.
      3. On every alternate layer (i.e., when the layer index mod 2 equals 1), additional cross-group entanglement is performed by applying CZ gates
         between qubit i and qubit (i+5) mod 10 (i.e., pairing qubits: 0-5, 1-6, 2-7, 3-8, 4-9).
    This design encodes the data into the quantum circuit without trainable parameters, and is intended for 10-qubit simulators.
    
    Args:
        n_qubits (int): Number of qubits to use. The design assumes n_qubits divides the input dimension evenly.
        reps (int, optional): Number of layers (groups) to apply. Default is 8.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Enhanced Cross-Group RY Feature Map.
        
        Args:
            n_qubits (int): number of qubits
            reps (int, optional): number of layers (groups) to apply. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Cross-Group RY Feature Map.
        
        The 80-dimensional input is divided into groups of size equal to the number of qubits.
        For each group:
          - Each qubit is rotated around the Y axis by π times the feature value.
          - A cyclic entanglement using CZ gates in a ring topology is applied.
          - On every alternate layer (when the group index is odd), additional cross-group CZ entanglement is applied
            between qubits i and i+5 (for i in range(n_qubits/2)).
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Ensure that the input length is compatible with the number of qubits and layers
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        num_groups = len(x) // self.n_qubits
        if num_groups != self.reps:
            # Optionally, adjust the number of repetitions to match the input or raise an error
            raise ValueError(f"Number of layers (reps) {self.reps} does not match the required layers {num_groups} from input length.")

        # Loop over each group (layer)
        for layer in range(num_groups):
            # Apply single-qubit RY rotations scaled by pi for each qubit
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = np.pi * float(x[feature_index])
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply cyclic CZ entanglement in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # On every alternate layer (i.e., when layer index is odd), add cross-group CZ entanglement
            if layer % 2 == 1:
                # Pair qubit i with qubit (i + n_qubits//2) mod n_qubits
                half = self.n_qubits // 2
                for qubit in range(half):
                    qml.CZ(wires=[qubit, qubit + half])
