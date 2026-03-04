import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class implementing the Enhanced Layered Multi-Axis Re-uploading Map.
    
    In this feature map the 80-dimensional input is partitioned into 10 groups of 8 features.
    For each of the 8 re-uploading layers, each qubit is encoded with triple-axis rotations
    (RX, RY, and RZ) where the rotation angles are fixed multiples (alpha, beta, gamma) of the 
    corresponding normalized feature values. After the rotations, a two-tier entanglement strategy is 
    applied. First, a ring entanglement is established by linking the qubits in a circular topology 
    using CNOT gates. Then a star entanglement pattern is applied by connecting a central qubit –
    determined dynamically based on the highest variance across the feature groups – with all the other 
    qubits. This dual entanglement structure is designed to capture both local and global correlations 
    in the feature data.
    
    Note: The circuit is designed to work independently of the number of qubits, though here it will be
    executed on a 10-qubit simulator, with 80 features (10 groups each having 8 features).
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, gamma: float = 0.5, reps: int = 8) -> None:
        """Initialize the Seed feature map class.
        
        Args:
            n_qubits (int): Number of qubits. (For the given dataset, n_qubits should be 10.)
            alpha (float, optional): Scaling factor for RX rotations. Default is 0.5.
            beta (float, optional): Scaling factor for RY rotations. Default is 0.5.
            gamma (float, optional): Scaling factor for RZ rotations. Default is 0.5.
            reps (int, optional): Number of re-uploading layers. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The 80-dimensional input is divided into 10 groups of 8 features. For each re-uploading layer,
        every qubit is encoded with triple-axis rotations using the feature value associated with that layer. 
        Afterwards, a ring entanglement (via CNOTs in a circular topology) followed by a star entanglement 
        (with the central qubit chosen based on the highest variance among feature groups) is applied.
        
        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Check that the input dimension matches the expected size
        expected_dim = self.n_qubits * self.reps
        if len(x) != expected_dim:
            raise ValueError(f"Input data dimension {len(x)} does not match expected dimension {expected_dim}.")

        # Determine the central qubit for star entanglement based on the variance of each feature group.
        # Each qubit is associated with a group of 'reps' features.
        variances = []
        for j in range(self.n_qubits):
            group_features = x[j * self.reps:(j + 1) * self.reps]
            var_value = np.var(group_features)
            variances.append(var_value)
        central_qubit = int(np.argmax(variances))

        # Loop over each re-uploading layer
        for layer in range(self.reps):
            # Apply triple-axis rotations for each qubit with the corresponding feature value
            for qubit in range(self.n_qubits):
                feature_index = qubit * self.reps + layer
                feature_value = x[feature_index]
                # Apply rotations: RX, RY, and RZ with scaled feature values.
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RY(phi=self.beta * feature_value, wires=[qubit])
                qml.RZ(phi=self.gamma * feature_value, wires=[qubit])

            # Apply ring entanglement: connect qubits in a circular topology using CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            # Closing the ring by connecting the last qubit with the first qubit
            qml.CNOT(wires=[self.n_qubits - 1, 0])

            # Apply star entanglement: connect the central qubit with all other qubits
            for qubit in range(self.n_qubits):
                if qubit != central_qubit:
                    qml.CNOT(wires=[central_qubit, qubit])
