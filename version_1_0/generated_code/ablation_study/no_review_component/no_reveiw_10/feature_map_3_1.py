import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Skip-Reuploading Feature Map.

    This feature map divides an 80-dimensional input into 8 layers (re-uploading steps), where each layer
    processes 10 features on a 10-qubit system. In every layer, the following operations are performed:
      1. Skip connection: Each qubit undergoes an RX rotation with angle δ multiplied by its corresponding feature,
         injecting the raw data at each layer.
      2. Star entanglement: A set of CNOT gates are applied where a designated central qubit (qubit 0) acts as the
         control for all other qubits, reinforcing a global correlation.
      3. Ring entanglement: A series of adjacent CNOT gates wraps the qubits in a closed chain (cyclic) to capture
         local correlations.
      4. Data processing rotations: A sequential series of rotations is applied on each qubit, namely RX, RY, and RZ
         with angles α, β, and γ (multiplied by the corresponding feature) respectively.

    The overall unitary for each layer is given by:
        U_layer = (⊗ RX(δ·x)) · U_star · U_ring · (⊗ (R_z(γ·x) R_y(β·x) R_x(α·x)))

    The 80-dimensional input x is expected to be arranged in groups of 10 features per layer.
    """

    def __init__(self, n_qubits: int, delta: float = 0.3, alpha: float = 0.5, beta: float = 0.5, gamma: float = 0.5, reps: int = 8) -> None:
        """Initialize the Hierarchical Skip-Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits, should be 10 for the current setup.
            delta (float, optional): Scaling factor for the skip connection RX rotations. Default is 0.3.
            alpha (float, optional): Scaling factor for the RX rotations in the processing block. Default is 0.5.
            beta (float, optional): Scaling factor for the RY rotations in the processing block. Default is 0.5.
            gamma (float, optional): Scaling factor for the RZ rotations in the processing block. Default is 0.5.
            reps (int, optional): Number of layers (re-uploading steps). Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.delta: float = delta
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Hierarchical Skip-Reuploading Feature Map.

        The circuit is built in 8 layers. In each layer:
          - First, a skip connection RX gate is applied on each qubit using angle δ*x_i.
          - Then, a star entanglement block is implemented using CNOT gates from the central qubit (qubit 0) to all others.
          - Afterwards, a ring entanglement block is executed using adjacent CNOT gates (with cyclic connectivity).
          - Finally, a series of processing rotations is applied on each qubit: RX(α*x_i) followed by RY(β*x_i) and RZ(γ*x_i).

        Args:
            x (np.ndarray): Input data array of shape (80,), where each group of 10 features corresponds to a layer.
        """
        expected_dim = self.n_qubits * self.reps  # for a 10-qubit system over 8 layers, expected dimension is 80
        if len(x) != expected_dim:
            raise ValueError(f"Input data dimension {len(x)} does not match expected dimension {expected_dim}.")

        # Loop over each layer
        for layer in range(self.reps):
            # Calculate the starting index for this layer
            layer_start = layer * self.n_qubits
            
            # 1. Skip connection: Each qubit gets an RX rotation with angle delta * feature_value
            for qubit in range(self.n_qubits):
                feature_index = layer_start + qubit
                feature_value = x[feature_index]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. Star entanglement: Use qubit 0 as the central qubit and entangle it with all other qubits
            for target in range(1, self.n_qubits):
                qml.CNOT(wires=[0, target])

            # 3. Ring entanglement: Apply CNOT in a cyclic manner to connect adjacent qubits
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # 4. Data processing rotations: Sequential RX, RY and RZ rotations on each qubit using the same feature values
            for qubit in range(self.n_qubits):
                feature_index = layer_start + qubit
                feature_value = x[feature_index]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RY(phi=self.beta * feature_value, wires=[qubit])
                qml.RZ(phi=self.gamma * feature_value, wires=[qubit])
