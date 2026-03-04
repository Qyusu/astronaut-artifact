import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class UniformDualEntanglementMap(BaseFeatureMap):
    """Uniform Dual-Entanglement Map.

    This feature map divides the 80 normalized features into 8 exclusive groups of 10 features each. In each layer:
      - Each qubit is rotated sequentially with an R_Z gate followed by an R_X gate. The rotation angle is computed as
        π multiplied by a fixed scaling parameter λ (default 1.0) and the corresponding feature value.
      - A reversed cyclic entanglement is applied, where every qubit is entangled with its immediate predecessor modulo 10 using CNOT gates.
      - A secondary entanglement sub-layer is applied by connecting each qubit to the qubit two positions before (modulo 10) using CNOT gates.

    This design captures both local and next-nearest neighbor correlations, aligning with scalable quantum processing architectures.
    """

    def __init__(self, n_qubits: int = 10, lambda_param: float = 1.0) -> None:
        """Initialize the Uniform Dual-Entanglement Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. For an 80-dimensional feature vector divided into 8 layers, this should be 10.
            lambda_param (float): Fixed scaling parameter for the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_param: float = lambda_param
        self.n_layers: int = 8  # There are 8 layers since 80 features / 10 features per layer

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Dual-Entanglement Map feature map.

        The circuit construction follows these steps for each of the 8 layers:
          1. For each qubit (0 to 9):
             - Compute the rotation angle as π * λ * x[i], where i = 10 * layer + qubit.
             - Apply an R_Z rotation with the computed angle.
             - Apply an R_X rotation with the computed angle.
          2. Apply reversed cyclic entanglement by using CNOT gates from each qubit j to qubit (j-1) mod n_qubits.
          3. Apply a next-nearest neighbor entanglement sub-layer via CNOT gates from each qubit j to qubit (j-2) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features: int = self.n_layers * self.n_qubits
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have {total_features} features, but got {x.shape[0]}")

        # Process each layer
        for layer in range(self.n_layers):
            # Apply single-qubit rotations for the current layer
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = np.pi * self.lambda_param * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])

            # Apply reversed cyclic entanglement: each qubit j controls a CNOT targeting qubit (j-1) mod n_qubits
            for j in range(self.n_qubits):
                target: int = (j - 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Apply secondary entanglement: next-nearest neighbor CNOT from each qubit j to qubit (j-2) mod n_qubits
            for j in range(self.n_qubits):
                target: int = (j - 2) % self.n_qubits
                qml.CNOT(wires=[j, target])
