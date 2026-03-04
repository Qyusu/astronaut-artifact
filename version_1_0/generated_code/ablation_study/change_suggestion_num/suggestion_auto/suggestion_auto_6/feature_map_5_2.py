import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Reversed Cyclic Map with Inverted Rotation Order feature map.

    This feature map partitions the 80-dimensional PCA-reduced MNIST input into 8 non-overlapping layers. Each layer
    is processed on a circuit with a specified number of qubits (e.g., 10 qubits as used in simulation). Within every
    layer, the mapping is performed by first applying an R_X rotation followed by an R_Z rotation to each qubit.
    The rotation angles are computed as π times the corresponding normalized feature value. After the rotations are
    applied in each layer, a uniform reversed cyclic entanglement is effected by applying CNOT gates from each qubit
    to its immediate predecessor (using modulo arithmetic on the qubit indices).

    Formula:
      Φ(x) = ∏ₗ₌₁⁸ [ U_rev ( ⨂ⱼ₌₁¹⁰ R_X(π * x₍₁₀(l₋₁)+j₎) R_Z(π * x₍₁₀(l₋₁)+j₎) ) ],
    where
      U_rev = ∏ⱼ₌₀⁹ CNOT( j, (j - 1) mod 10 ).
    """

    def __init__(self, n_qubits: int, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Uniform Reversed Cyclic Map with Inverted Rotation Order feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should evenly divide 80 (e.g., 10).
            rotation_multiplier (float, optional): Scaling factor for the rotation angles. The rotation angle is given by
                                                   rotation_multiplier * feature_value. Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Reversed Cyclic Map with Inverted Rotation Order.

        The 80-dimensional input is split into non-overlapping groups (layers), each of size equal to n_qubits.
        For each layer l and each qubit j in that layer:
          - The feature index is calculated as: index = l * n_qubits + j
          - An R_X rotation is applied with angle = rotation_multiplier * x[index]
          - Followed by an R_Z rotation with the same angle
        After processing the rotations in a layer, a reversed cyclic entanglement is introduced by applying a CNOT
        gate from each qubit j to qubit ((j - 1) mod n_qubits).

        Args:
            x (np.ndarray): Input data array with shape (80,), containing normalized feature values in [0, 1].
        """
        
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")
        
        # Ensure the features can be divided evenly into layers of size n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of features (80) must be an integer multiple of n_qubits.")
        
        n_layers = 80 // self.n_qubits
        
        # Loop over each layer corresponding to a block of features
        for l in range(n_layers):
            # Apply rotations for each qubit in the layer
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + j
                angle = self.rotation_multiplier * x[feature_index]
                
                # First apply R_X followed by R_Z using the computed rotation angle
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # Apply uniform reversed cyclic entanglement across all qubits
            for j in range(self.n_qubits):
                target = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
