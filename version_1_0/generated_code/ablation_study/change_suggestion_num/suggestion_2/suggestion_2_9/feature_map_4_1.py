import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OptimizedHybridBlockRotationDoubleCyclicEntRepetitionFeatureMap(BaseFeatureMap):
    """
    Optimized Hybrid Block Rotation with Double Cyclic Entanglement Repetition Feature Map.

    This feature map divides an 80-dimensional input into non-overlapping groups, one per qubit (typically 10 qubits,
    each handling 8 features). For each qubit, an alternating block of RZ and RY rotations encodes the local features.
    The rotation angle for each feature is computed as:

        angle = (alpha * π + beta * δ_{ij}) * x_feature

    where x_feature is the normalized value of the feature, δ_{ij} is a fixed, precomputed variance factor for that
    feature, and alpha and beta are fixed non-trainable parameters (commonly set to 1.0).

    After applying the local rotations, a cyclic ring entanglement layer is implemented by applying CNOT gates
    between each qubit and its neighbor in a ring topology. This entire block (local rotations followed by entanglement)
    is repeated twice to reinforce global correlations with minimal circuit depth.

    The overall operation is given by:

        |Φ(x)⟩ = [ U_ring · (⊗_{i=1}^{n_qubits} ∏_{j=1}^{group_size} RZ((απ + βδ_{ij}) x_{ij}) RY((απ + βδ_{ij}) x_{ij}) ) ]^2 |0⟩^(⊗ n_qubits)

    where group_size = 80/n_qubits. This implementation is independent of the number of qubits provided that
    80 is divisible by n_qubits. For the intended execution, n_qubits should be 10.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, delta_factors: np.ndarray = None) -> None:
        """Initialize the Optimized Hybrid Block Rotation with Double Cyclic Entanglement Repetition Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, a typical value is 10.
            alpha (float, optional): Scaling factor for π in the rotation angle. Default is 1.0.
            beta (float, optional): Scaling factor for the fixed variance component in the rotation angle. Default is 1.0.
            delta_factors (np.ndarray, optional): Precomputed fixed variance factors for each of the 80 features.
                                                  Expected to be a 1D numpy array with 80 elements. 
                                                  If None, a zero vector is used, reducing the encoding to (alpha * π) * x.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        
        # For double repetition as specified by the design
        self.reps: int = 2
        
        # If no delta_factors are provided, default to a zero vector of length 80
        if delta_factors is None:
            self.delta_factors = np.zeros(80)
        else:
            if delta_factors.shape[0] != 80:
                raise ValueError(f"delta_factors must be a 1D numpy array of length 80, but got shape {delta_factors.shape}.")
            self.delta_factors = delta_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Optimized Hybrid Block Rotation with Double Cyclic Entanglement Repetition feature map.

        The input 80-dimensional vector is partitioned into groups, each mapped to a corresponding qubit. For each feature
        in the group (with group_size = 80/n_qubits), the rotation angles for RZ and RY gates are computed as:

            angle = (alpha * π + beta * δ) * x_feature

        After encoding local features with rotations, a cyclic ring entanglement layer is applied to induce global
        correlations across the qubits by performing CNOT operations in a closed loop. This entire block of rotations
        and entanglement is repeated twice.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Check that the features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        group_size: int = 80 // self.n_qubits
        
        # Repeat the rotation and entanglement block twice as specified
        for _ in range(self.reps):
            # Local rotations for each qubit
            for qubit in range(self.n_qubits):
                for j in range(group_size):
                    feature_index = qubit * group_size + j
                    # Compute the rotation angle for the current feature
                    angle = (self.alpha * np.pi + self.beta * self.delta_factors[feature_index]) * x[feature_index]
                    # Apply RZ rotation
                    qml.RZ(phi=angle, wires=[qubit])
                    # Apply RY rotation
                    qml.RY(phi=angle, wires=[qubit])
            
            # Apply cyclic ring entanglement: connect each qubit to the next in a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
