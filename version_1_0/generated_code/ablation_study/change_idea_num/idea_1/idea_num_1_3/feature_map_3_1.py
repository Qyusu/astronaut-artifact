import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingHybridRingSkipFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Hybrid Ring-Skip Entanglement Feature Map.

    This feature map encodes 80 PCA-reduced, normalized features into a 10-qubit circuit. Each qubit is assigned 8 features
    in a cyclic manner. For each assigned feature, an RY rotation is applied with an angle equal to π times the feature
    value. After the rotations in each cyclic layer, the circuit first applies a ring entanglement using nearest-neighbor
    CNOT gates and then a skip entanglement by connecting qubits separated by 5 positions (i.e., q0 with q5, q1 with q6,
    etc.).

    The overall unitary is given by:
        U(x) = ∏ₗ₌₁ᴸ [ E_hybrid ⋅ ⨂₍ᵢ₌₁₎¹⁰ ( ∏₍ⱼ₌₀₎⁷ R_y(π ⋅ x₍ᵢ+10j₎) ) ],
    where E_hybrid = (∏₍ᵢ₌₁₎¹⁰ CNOT(qᵢ, q₍(i mod 10)+1₎)) · (∏₍ᵢ₌₁₎⁵ CNOT(qᵢ, qᵢ₊₅)).

    Attributes:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        layers (int): Number of cyclic re-uploading layers. Default is 2.

    Note:
        The input x must be a one-dimensional numpy array with shape (80,), where each value is normalized to [0.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2) -> None:
        """Initialize the Cyclic Re-uploading Hybrid Ring-Skip Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the quantum circuit. Defaults to 10.
            layers (int, optional): Number of cyclic re-uploading layers in the circuit. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using cyclic re-uploading and hybrid entanglement.

        For each of the L layers, the circuit applies the following operations:
          1. For each qubit, apply 8 RY rotations sequentially using the assigned features in a cyclic order.
          2. Apply ring entanglement by connecting each qubit with its neighbor (with the last qubit connecting back to the first).
          3. Apply skip entanglement by connecting qubits 0-4 with qubits 5-9 respectively.

        Args:
            x (np.ndarray): A 1D numpy array of shape (80,) with values in [0.0, 1.0].
        """
        n_features: int = x.shape[0]
        rotations_per_qubit: int = n_features // self.n_qubits  # For 80 features and 10 qubits, this equals 8
        
        # Repeat the cyclic layer L times
        for layer in range(self.layers):
            # Apply cyclic RY rotations: each qubit gets its assigned rotation angles based on the input features
            for qubit in range(self.n_qubits):
                for j in range(rotations_per_qubit):
                    feature_index: int = qubit + self.n_qubits * j
                    angle: float = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[qubit])
            
            # Apply ring entanglement: connect each qubit with its neighbor in a cyclic manner
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
            
            # Apply skip entanglement: connect qubit i with qubit i+5 for i=0,...,4
            for i in range(self.n_qubits // 2):
                qml.CNOT(wires=[i, i + self.n_qubits // 2])
