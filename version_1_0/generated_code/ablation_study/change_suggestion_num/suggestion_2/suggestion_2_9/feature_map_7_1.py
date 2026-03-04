import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformHybridBlockDualCyclicEntanglementFeatureMap(BaseFeatureMap):
    """
    Uniform Hybrid Block with Dual-Cyclic Entanglement Feature Map.
    
    This feature map partitions an 80-dimensional input into 10 equal groups of 8 features, each assigned to a distinct qubit.
    For each qubit, an alternating sequence of RZ and RY rotations is applied. The rotation angle for each feature is
    determined by a uniform hybrid scaling function:

        angle = (α * π + β * δ) * x

    where α and β (alpha and beta) are fixed, uniform scaling parameters, and δ represents the normalized variance
    computed over the 8 features of the group. After performing the local rotations, a dual-cycle entanglement strategy
    is applied. The first cycle uses a standard cyclic ring entanglement (implemented via CNOT gates in a ring), and the
    second cycle applies a reversed cyclic ring entanglement to diversify the global correlation pattern.
    
    The overall circuit structure is as follows:
    
    |Φ(x)⟩ = U_{ring}^{(rev)}  •  [Local Rotations Block]  •  U_{ring}  •  [Local Rotations Block]  |0⟩^(⊗10)
    
    Note: This implementation assumes that the 80 input features can be evenly partitioned according
    to the number of qubits (here, 10 qubits with 8 features per qubit).
    """
    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 0.5) -> None:
        """Initialize the Uniform Hybrid Block with Dual-Cyclic Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically 10 qubits are used.
            alpha (float, optional): Uniform scaling parameter multiplied with π. Default is 1.0.
            beta (float, optional): Uniform scaling parameter multiplied with the group variance. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Hybrid Block with Dual-Cyclic Entanglement feature map.
        
        The 80-dimensional input vector is split into non-overlapping groups (each of size 80/n_qubits, here 8).
        For each group (assigned to a qubit), the normalized variance (δ) is computed. This δ, along with the uniform
        scaling parameters α and β, defines the rotation angle as:

             angle = (α * π + β * δ) * feature_value
        
        Alternating RZ and RY gates are applied sequentially for each feature in the group. After the local rotations,
        the circuit applies a standard cyclic ring entanglement layer followed by a reversed cyclic ring entanglement layer
        to enhance global feature fusion.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        
        group_size: int = 80 // self.n_qubits
        
        # First Local Rotation Block
        for qubit in range(self.n_qubits):
            # Extract group-specific features for the current qubit
            group_features: np.ndarray = x[qubit * group_size : (qubit + 1) * group_size]
            
            # Compute the normalized variance (δ) for the group
            group_variance: float = np.var(group_features)
            
            # Apply alternating RZ and RY rotations for each feature in the group
            for feature in group_features:
                angle: float = (self.alpha * np.pi + self.beta * group_variance) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Standard cyclic ring entanglement layer
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
        
        # Second Local Rotation Block (repeat the same local encoding)
        for qubit in range(self.n_qubits):
            group_features: np.ndarray = x[qubit * group_size : (qubit + 1) * group_size]
            group_variance: float = np.var(group_features)
            for feature in group_features:
                angle: float = (self.alpha * np.pi + self.beta * group_variance) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
        
        # Reversed cyclic ring entanglement layer
        # Iterate in reverse order to apply entanglement in the opposite (reversed) direction
        for qubit in reversed(range(self.n_qubits)):
            prev_qubit: int = (qubit - 1) % self.n_qubits
            qml.CNOT(wires=[qubit, prev_qubit])
