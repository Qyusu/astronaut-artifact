import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Residual Skip & Global Entanglement Map

    This feature map partitions an 80-dimensional input into 8 layers of 10 features each, tailored for a 10-qubit device.
    In each layer, for every qubit:
      1. A residual RX rotation is applied with an angle δ·x, directly re-uploading the raw feature (skip connection).
      2. A sequence of triple-axis rotations is performed:
         - RX with angle α·x
         - RY with angle β·x
         - RZ with angle γ·x
      3. Local ring entanglement is implemented with CNOT gates connecting each qubit to its neighbor in a ring structure.
      4. Global entanglement is achieved by applying CZ gates between every pair of qubits (all-to-all connectivity).
    
    The overall layer operation for layer l (with l = 1,...,8) is given by:
        U_layer = U_global · U_ring · (⊗_{j=1}^{10} [ RX(α·x_{10(l-1)+j}), RY(β·x_{10(l-1)+j}), RZ(γ·x_{10(l-1)+j}) ] · RX(δ·x_{10(l-1)+j}))
    Note: In PennyLane, operations are executed in the order they are called. Hence, the residual RX (skip connection) is applied first,
          followed by the triple-axis rotations, and then by the entanglement blocks.
    """

    def __init__(self, n_qubits: int, delta: float = 0.3, alpha: float = 0.5, beta: float = 0.5, gamma: float = 0.5, reps: int = 8) -> None:
        """Initialize the Residual Skip & Global Entanglement Map.

        Args:
            n_qubits (int): Number of qubits. For a 10-qubit simulator, this should be 10.
            delta (float, optional): Scaling factor for the residual RX rotation. Default is 0.3.
            alpha (float, optional): Scaling factor for the RX rotation in the triple-axis sequence. Default is 0.5.
            beta (float, optional): Scaling factor for the RY rotation in the triple-axis sequence. Default is 0.5.
            gamma (float, optional): Scaling factor for the RZ rotation in the triple-axis sequence. Default is 0.5.
            reps (int, optional): Number of layers. With 10 qubits per layer, the expected input dimension is reps * n_qubits (default 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Residual Skip & Global Entanglement Map.

        The input x is an 80-dimensional vector which is partitioned into 8 layers. For each layer:
          1. For every qubit, apply the following rotations using the corresponding feature value:
             a. Residual skip via RX with angle = delta * x.
             b. Triple-axis rotations:
                - RX with angle = alpha * x.
                - RY with angle = beta * x.
                - RZ with angle = gamma * x.
          2. Implement local ring entanglement by applying CNOT gates between each qubit and its neighbor in a ring topology.
          3. Apply global entanglement by executing CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits, ) (e.g. (80,) for 10 qubits and 8 layers).
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        # Process each layer
        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = layer_start + qubit
                feature_value = x[feature_index]

                # Residual skip connection: re-upload raw data via RX rotation
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

                # Triple-axis rotations: RX, then RY, then RZ with fixed linear scaling factors
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RY(phi=self.beta * feature_value, wires=[qubit])
                qml.RZ(phi=self.gamma * feature_value, wires=[qubit])

            # Local ring entanglement: Apply CNOT gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # Global entanglement: Apply CZ gates between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
