import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform Reversed Cyclic Map feature map.

    This feature map partitions the 80-dimensional PCA-reduced MNIST input into non-overlapping blocks. In the standard
    setting (on a 10-qubit simulator), the input is divided into 8 blocks of 10 features each. For each block (or layer),
    every qubit undergoes two fixed rotations: first an R_Z rotation and subsequently an R_X rotation, with the rotation
    angles computed as π multiplied by the corresponding feature value.

    After applying the rotations in each layer, a uniform reversed cyclic entanglement is applied over all qubits.
    In this reversed cyclic entanglement, each qubit acts as the control for a CNOT gate targeting its immediate
    predecessor (with index arithmetic modulo the number of qubits). This design maintains a deterministic,
    non-trainable encoding that maximizes the expressivity of the quantum kernel while keeping the gate structure
    straightforward and efficient for NISQ devices.

    Formula:
      Φ(x) = ∏ₗ₌₁⁸ [ U_rev ( ⊗₍ⱼ₌₁¹⁰ R_Z(π x_{10(l-1)+j}) R_X(π x_{10(l-1)+j}) ) ],
    where
      U_rev = ∏₍ⱼ₌₀⁹ CNOT_{j, (j-1) mod 10}.
    """

    def __init__(self, n_qubits: int, rotation_multiplier: float = np.pi) -> None:
        """Initialize the Uniform Reversed Cyclic Map feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should evenly divide 80 (e.g., 10).
            rotation_multiplier (float, optional): Multiplier for the rotation angles. Angle = rotation_multiplier * feature value.
                                                   Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Reversed Cyclic Map feature map.

        The 80-dimensional input is partitioned into non-overlapping blocks. In the standard setting with 10 qubits,
        the input is split into 8 blocks (layers) of 10 features each. For each layer l and each qubit j:
          - Compute the feature index as: feature_index = l * n_qubits + j
          - Apply an R_Z rotation with angle = rotation_multiplier * x[feature_index]
          - Apply an R_X rotation with the same angle
        After applying the rotations for the current layer, a reversed cyclic entanglement is performed by
        applying a CNOT gate from each qubit j to qubit ((j - 1) mod n_qubits).

        Args:
            x (np.ndarray): Input data array with shape (80,), containing normalized feature values in [0, 1].
        """
        
        if x.shape[0] != 80:
            raise ValueError("Input x must have 80 features.")
        
        # Ensure that the 80 features can be partitioned evenly into blocks of size n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of features (80) must be an integer multiple of n_qubits.")
        
        n_layers = 80 // self.n_qubits
        
        # Loop through each layer (each corresponding to a non-overlapping block of features)
        for l in range(n_layers):
            # For each qubit in the current layer
            for j in range(self.n_qubits):
                feature_index = l * self.n_qubits + j
                angle = self.rotation_multiplier * x[feature_index]
                
                # Apply the fixed rotations: R_Z followed by R_X
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Apply uniform reversed cyclic entanglement across all qubits:
            # Each qubit j controls a CNOT targeting the qubit at index (j-1) modulo n_qubits
            for j in range(self.n_qubits):
                target = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
