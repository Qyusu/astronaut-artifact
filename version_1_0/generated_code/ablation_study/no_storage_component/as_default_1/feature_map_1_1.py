import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if necessary


class LayeredDataReuploadingFeatureMap(BaseFeatureMap):
    """Layered Data Re-uploading Feature Map.

    This feature map partitions the 80-dimensional input vector into 8 groups of 10 features each.
    For each group, a min-max normalization is applied to adaptively scale the features.
    Each normalized feature is then linearly transformed by a rotation multiplier (default 2π) and used
    to parameterize sequential RZ and RX rotations on the corresponding qubit. A subsequent ring
    of CNOT gates entangles neighboring qubits, facilitating the propagation of local feature correlations.
    This sequence is repeated for all groups, achieving data re-uploading in each layer.

    Args:
        BaseFeatureMap: The base feature map class to be extended.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 8, rotation_multiplier: float = 2 * np.pi) -> None:
        """Initialize the Layered Data Re-uploading Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits used in the circuit. Defaults to 10.
            reps (int, optional): Number of layers (data re-uploading repetitions). Defaults to 8.
            rotation_multiplier (float, optional): Multiplier to scale the rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit feature map.
        
        The input 80-dimensional vector is partitioned into 8 groups of 10 features each. For every group,
        a min-max normalization is performed followed by a linear transformation to obtain rotation angles.
        These angles are used to apply sequential RZ and RX rotations on each qubit, and a ring of CNOT gates
        is subsequently applied to ensure entanglement between neighboring qubits.
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        expected_length: int = self.reps * self.n_qubits  # Expected length is 8 * 10 = 80
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")
        
        # Iterate over each layer (group of features)
        for rep in range(self.reps):
            # Extract the corresponding group (10 features per group)
            group_data: np.ndarray = x[rep * self.n_qubits:(rep + 1) * self.n_qubits]
            
            # Normalize the group data using min-max normalization
            group_min: float = np.min(group_data)
            group_max: float = np.max(group_data)
            group_range: float = group_max - group_min
            if group_range == 0:
                group_range = 1  # Avoid division by zero in case of a flat group
            normalized_features: np.ndarray = (group_data - group_min) / group_range
            
            # Compute rotation angles mapping [0,1] to [0, 2π] (or scaled by rotation_multiplier)
            angles: np.ndarray = self.rotation_multiplier * normalized_features
            
            # Apply sequential RZ and RX rotations on each qubit
            for i in range(self.n_qubits):
                qml.RZ(phi=angles[i], wires=[i])
                qml.RX(phi=angles[i], wires=[i])
            
            # Apply ring entanglement with CNOT gates between neighboring qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            # Close the ring by connecting the last qubit with the first
            qml.CNOT(wires=[self.n_qubits - 1, 0])
