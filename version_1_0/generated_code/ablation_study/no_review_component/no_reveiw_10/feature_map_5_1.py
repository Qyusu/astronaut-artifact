import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Enhanced Residual Dual Re-uploading Map

    This feature map implements the Enhanced Residual Dual Re-uploading Map:
      - The 80-dimensional normalized input vector is divided into 8 layers, each mapping 10 features onto the qubit register.
      - Each layer (for a 10-qubit system) performs the following operations:
          1. Preliminary residual skip connection: For each qubit, an RX gate with angle δ · x is applied.
          2. Main rotation block: For each qubit, sequential rotations are applied in the order:
             RX(α · x) → RY(β · x) → RZ(γ · x).
          3. Ring entanglement: CNOT gates are applied between each qubit and its adjacent qubit (with periodic boundary conditions) to capture local correlations.
          4. Global entanglement: CZ gates are applied between every pair of distinct qubits to enforce long-range connectivity.
          5. Post-entanglement re-uploading: For each qubit, a final RX gate with angle ζ · x is applied to reinforce the input feature.

    The expected input dimension is reps * n_qubits (default 8 * 10 = 80).
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, gamma: float = 0.5, delta: float = 0.5, zeta: float = 0.5, reps: int = 8) -> None:
        """Initialize the Enhanced Residual Dual Re-uploading Map.

        Args:
            n_qubits (int): Number of qubits. For a 10-qubit simulator, this should be 10.
            alpha (float, optional): Scaling factor for the RX gate in the main rotation block. Default is 0.5.
            beta (float, optional): Scaling factor for the RY gate in the main rotation block. Default is 0.5.
            gamma (float, optional): Scaling factor for the RZ gate in the main rotation block. Default is 0.5.
            delta (float, optional): Scaling factor for the preliminary residual RX rotation. Default is 0.5.
            zeta (float, optional): Scaling factor for the post-entanglement RX re-uploading. Default is 0.5.
            reps (int, optional): Number of layers. Expected input dimension is reps * n_qubits (default 8 * 10 = 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.delta: float = delta
        self.zeta: float = zeta
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Residual Dual Re-uploading Map.

        The circuit is constructed layer-by-layer. In each layer (indexed by l):
          1. Apply a preliminary residual skip connection: for each qubit j, perform RX(δ * x_{l*n_qubits + j}).
          2. Perform the main rotation block: for each qubit j, apply sequentially:
             RX(α * x_{l*n_qubits + j}), RY(β * x_{l*n_qubits + j}), and RZ(γ * x_{l*n_qubits + j}).
          3. Apply a ring entanglement using CNOT gates in a cyclic manner: for each qubit j, CNOT between qubit j and qubit (j+1) mod n_qubits.
          4. Apply a global entanglement: for every pair of distinct qubits (i, j) with i < j, apply CZ.
          5. Finally, apply a post-entanglement re-uploading: for each qubit j, perform RX(ζ * x_{l*n_qubits + j}).

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits, ) (e.g., (80,) for 10 qubits and 8 layers).
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        # Process each layer
        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # 1. Preliminary residual skip connection: RX(delta * x) for each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.delta * feature_value, wires=[qubit])

            # 2. Main rotation block: RX(alpha * x), RY(beta * x), and RZ(gamma * x) for each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RY(phi=self.beta * feature_value, wires=[qubit])
                qml.RZ(phi=self.gamma * feature_value, wires=[qubit])

            # 3. Ring entanglement: Apply CNOT between each qubit and its neighbor in a cyclic (ring) topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # 4. Global entanglement: Apply CZ between every pair of distinct qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 5. Post-entanglement re-uploading: Additional RX rotation with angle zeta * x for each qubit
            for qubit in range(self.n_qubits):
                idx = layer_start + qubit
                feature_value = x[idx]
                qml.RX(phi=self.zeta * feature_value, wires=[qubit])
