import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformChainReuploadingFeatureMap(BaseFeatureMap):
    """Uniform Chain Reuploading Feature Map class.

    This feature map divides an 80-dimensional PCA-reduced input into 8 consecutive blocks of 10 features each.
    Each block is sequentially reuploaded in the circuit over 8 layers. In each layer, every qubit is rotated
    about the y-axis using an R_y gate with an angle equal to π multiplied by the corresponding normalized
    feature value. Following the rotations, a chain entanglement is executed by applying CNOT gates linking
    qubit 0 → 1, 1 → 2, ..., 8 → 9, and optionally a periodic entanglement is applied by connecting qubit 9
    back to qubit 0. This periodic entanglement can be enabled or disabled via a parameter, allowing for adaptive
    tuning based on the separability of the data.

    The overall quantum circuit is given by:

      |Φ(x)⟩ = ∏(j=1 to 8) [ (∏(i=1 to 9) CNOT(i, i+1)) · (CNOT(10, 1) if enabled) · (∏(i=1 to 10) R_y(π·x[10(j-1)+i]) ) ] |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, apply_periodic: bool = True) -> None:
        """Initialize the Uniform Chain Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of reuploading layers. For an 80-dimensional input divided into blocks of 10,
                            the default is 8 layers.
            apply_periodic (bool): If True, apply a periodic CNOT connection between the last and first qubit in
                                   each layer to form a closed chain. Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.apply_periodic = apply_periodic

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Chain Reuploading Feature Map.

        The 80-dimensional input vector x is split into n_layers consecutive blocks, each of size n_qubits.
        For each layer, the circuit performs the following steps:
          1. For each qubit, apply an R_y rotation with an angle computed as π multiplied by the corresponding
             feature value.
          2. Execute a chain entanglement by applying sequential CNOT gates from qubit 0 to qubit 9.
          3. Optionally, apply a periodic entanglement by connecting the last qubit back to the first qubit.

        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            # Apply R_y rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply chain entanglement: sequential CNOTs linking qubit 0 -> 1, 1 -> 2, ..., 8 -> 9
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Optionally, apply periodic entanglement by connecting the last qubit back to the first
            if self.apply_periodic:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
