import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Uniform R_y Reuploading Feature Map.

    This feature map encodes an 80-dimensional normalized input (obtained via PCA) into a quantum state for a 10-qubit system.
    The input is split into 8 consecutive blocks of 10 features each. In each of the 8 layers, every qubit is rotated about the
    y-axis using an R_y gate with an angle equal to π times the corresponding feature value. After the rotation layer, a fixed
    chain of CNOT gates (applied sequentially from qubit 0 to 1, 1 to 2, ..., 8 to 9) is used to generate robust global entanglement
    and ensure coherent phase accumulation across the circuit.

    The circuit is represented by the following formula:
       |Φ(x)⟩ = ∏₍j=1₎⁸ [ ∏₍i=1₎¹⁰ R_y(π · x₍10(j-1)+i₎) · ∏₍i=1₎⁹ CNOT(i, i+1) ] |0⟩^(⊗10)

    This design uses a uniform, non-trainable, and linear encoding strategy which leverages the periodic nature of the R_y rotations in
    order to fully capture and propagate the input information through the quantum circuit.
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, rotation_scale_Ry: float = np.pi) -> None:
        """Initialize the Uniform R_y Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input with 8 layers, n_qubits should be 10.
            num_layers (int, optional): Total number of layers in the circuit. Default is 8.
            rotation_scale_Ry (float, optional): Scaling factor for the R_y rotations (default is π).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.rotation_scale_Ry: float = rotation_scale_Ry
        # Total number of features should be num_layers * n_qubits (i.e., 8*10 = 80)
        self.total_features: int = self.num_layers * self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform R_y Reuploading Feature Map.

        The circuit is built using 8 layers. In each layer j (for j = 1 to 8):
          1. A block of 10 features is selected from the input vector.
          2. An R_y rotation is applied to each qubit with an angle of rotation_scale_Ry * feature_value (with rotation_scale_Ry defaulted to π).
          3. A chain of CNOT gates is applied sequentially across the qubits (from qubit 0 to 1, 1 to 2, ..., 8 to 9) to instill entanglement.

        Args:
            x (np.ndarray): Input feature vector with shape (80,), where the features are arranged in 8 blocks of 10 features each.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        # Loop over each layer
        for layer in range(self.num_layers):
            # Determine the indices for the current block of 10 features
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Apply an R_y rotation on each qubit using the feature values scaled by π
            for qubit in range(self.n_qubits):
                angle = self.rotation_scale_Ry * feature_block[qubit]
                qml.RY(phi=angle, wires=qubit)

            # Apply a sequential chain of CNOT gates for entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
