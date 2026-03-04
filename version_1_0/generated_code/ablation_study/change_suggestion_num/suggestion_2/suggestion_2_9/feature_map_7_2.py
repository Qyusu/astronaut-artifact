import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedFixedVarianceBlockSingleCyclicEntanglementFeatureMap(BaseFeatureMap):
    """
    Simplified Fixed-Variance Block with Single Cyclic Entanglement Feature Map.
    
    This feature map takes an 80-dimensional input (PCA-reduced features) and first sorts the components in
    descending order (as a proxy for ordering by variance). It then divides these features evenly into groups
    (one per qubit; typically 10 qubits with 8 features each). For each group, the variance (δ) is computed
    and used to determine a fixed rotation angle via a linear function:
      
         angle = (π + β * δ) * feature_value
      
    Each qubit receives sequential RZ and RY rotations with the computed angle for each feature in its group.
    Finally, a single cyclic ring entanglement is applied using CNOT gates connecting adjacent qubits in a loop.
    
    Note: This implementation assumes that the input features can be evenly partitioned according to the
    number of qubits provided.
    """
    def __init__(self, n_qubits: int, beta: float = 0.5) -> None:
        """Initialize the Simplified Fixed-Variance Block with Single Cyclic Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically 10 qubits are used.
            beta (float, optional): Scaling parameter applied to the computed group variance. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Fixed-Variance Block with Single Cyclic Entanglement feature map.
        
        The input 80-dimensional vector is first sorted in descending order, aligning the PCA components (assumed
        to be ordered by variance) from highest to lowest. The sorted vector is partitioned into groups, each assigned
        to a qubit. For each group, the group variance (δ) is computed, and every feature in that group is encoded via
        sequential RZ and RY rotations with angle:
            angle = (π + β * δ) * feature_value
        After all local rotations, a cyclic ring entanglement layer is applied using CNOT gates connecting adjacent qubits.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
            
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
            
        group_size: int = 80 // self.n_qubits
        
        # Sort the PCA components in descending order.
        # This assumes that sorting the feature values is a valid proxy for ordering components by their statistical variance.
        sorted_indices = np.argsort(x)[::-1]
        x_sorted = x[sorted_indices]
        
        # Local Rotation Block: apply sequential RZ and RY rotations on each qubit based on its group features
        for qubit in range(self.n_qubits):
            group_features: np.ndarray = x_sorted[qubit * group_size:(qubit + 1) * group_size]
            
            # Compute the variance (δ) for this group
            group_variance: float = np.var(group_features)
            
            # Apply rotations for each feature in the group
            for feature in group_features:
                angle: float = (np.pi + self.beta * group_variance) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Single cyclic ring entanglement layer using CNOT gates arranged in a loop
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
