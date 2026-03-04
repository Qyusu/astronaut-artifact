import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class LayeredBlockEncoderWithChainEntanglement(BaseFeatureMap):
    """Layered Block Encoder with Chain Entanglement feature map.

    This feature map splits the 80-dimensional input (obtained via PCA reduction) into
    n_qubits groups. For each group, a sequence of alternating RX and RZ rotations is applied on
    the corresponding qubit using a fixed linear scaling of the input features. Following the
    rotations, a cyclic chain of CNOT gates is applied to entangle adjacent qubits, thereby
    establishing robust cross-feature correlations. Repeating these layers builds a richly expressive
    quantum state.

    The overall circuit is given by:
       |Φ(x)⟩ = (∏ₗ₌₁ᴸ U_CNOT ∏ᵢ₌₁ⁿ_q ∏ⱼ₌₁ᵍ R_j(cᵢⱼ · x[i*group_size + j])) |0⟩,
    where n_q = n_qubits and group_size = input_dimension / n_qubits. 
    
    Args:
        n_qubits (int): Number of qubits. Must evenly divide 80 (default is 10).
        num_layers (int): Number of layers to repeat the rotation and entanglement blocks (default is 1).
        scale (float): Scaling factor applied to the input features to compute rotation angles (default is pi).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 1, scale: float = np.pi) -> None:
        
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layered Block Encoder with Chain Entanglement.

        The 80-dimensional input is divided equally among the qubits (each qubit gets group_size features).
        For each group, alternating RX and RZ rotation gates are applied using a linear function (scale * x_i).
        After processing all qubits, a cyclic chain of CNOT gates entangles adjacent qubits.
        This operation is repeated for the defined number of layers.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension (expected 80 features) must be divisible by the number of qubits.")

        group_size: int = x.shape[0] // self.n_qubits

        # Repeat the layer block for the specified number of layers
        for layer in range(self.num_layers):
            # Apply rotation gates on each qubit based on its corresponding input features
            for qubit in range(self.n_qubits):
                start_index: int = qubit * group_size
                for j in range(group_size):
                    # Compute rotation angle using a fixed linear scaling for normalization
                    angle: float = self.scale * x[start_index + j]
                    if j % 2 == 0:
                        # Even index: apply RX rotation
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        # Odd index: apply RZ rotation
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Apply a cyclic chain of CNOT gates to entangle adjacent qubits
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
