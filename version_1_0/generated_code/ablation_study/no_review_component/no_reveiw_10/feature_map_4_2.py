import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Interleaved Phase-Enhanced Cyclic Map

    This feature map divides an 80-dimensional normalized input into 8 cyclic layers, each mapping 10 features onto a 10-qubit register.
    For each layer and each qubit the following operations are performed in sequence:
      1. RX rotation to encode the raw feature: RX(α * x).
      2. RZ rotation: RZ(β * x).
      3. RY rotation: RY(θ * x).
      4. Additional phase rotation implemented as PhaseShift: PhaseShift(λ * x).

    After the rotation stage in each layer, a two-phase entanglement is applied:
      - First, a nearest-neighbor CZ ring: for each qubit j, apply CZ between qubit j and (j+1) mod n_qubits.
      - Second, a second-neighbor CZ layer: for each qubit j, apply CZ between qubit j and (j+2) mod n_qubits.

    The input dimension must be equal to reps * n_qubits (default 80 = 8 * 10).
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.5, theta: float = 0.5, lam: float = 0.5, reps: int = 8) -> None:
        """Initialize the Interleaved Phase-Enhanced Cyclic Map.

        Args:
            n_qubits (int): Number of qubits. For a 10-qubit simulator, this should be 10.
            alpha (float, optional): Scaling factor for the RX rotation. Default is 0.5.
            beta (float, optional): Scaling factor for the RZ rotation. Default is 0.5.
            theta (float, optional): Scaling factor for the RY rotation. Default is 0.5.
            lam (float, optional): Scaling factor for the additional PhaseShift rotation. Default is 0.5.
            reps (int, optional): Number of layers. The expected input dimension is reps * n_qubits (default 80 features for 10 qubits and 8 layers).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.theta: float = theta
        self.lam: float = lam
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Interleaved Phase-Enhanced Cyclic Map.

        The input x is an 80-dimensional vector which is divided into 'reps' layers (each of n_qubits features). In each layer:
          1. For every qubit, apply the following rotations in order:
             a. RX rotation with angle = alpha * x
             b. RZ rotation with angle = beta * x
             c. RY rotation with angle = theta * x
             d. PhaseShift rotation with angle = lam * x
          2. Apply a nearest-neighbor entanglement block using CZ gates in a cyclic (ring) topology.
          3. Apply a second-neighbor entanglement block using CZ gates between qubits that are two positions apart.

        Args:
            x (np.ndarray): Input data array of shape (reps * n_qubits, ) (e.g. (80,) for 10 qubits and 8 layers).
        """
        expected_dim = self.n_qubits * self.reps
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data dimension {x.shape[0]} does not match expected dimension {expected_dim}.")

        # Process each cyclic layer
        for layer in range(self.reps):
            layer_start = layer * self.n_qubits

            # Apply rotations on each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = layer_start + qubit
                feature_value = x[feature_index]

                # Sequence of rotations: RX, RZ, RY, and an additional PhaseShift
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])
                qml.RY(phi=self.theta * feature_value, wires=[qubit])
                qml.PhaseShift(phi=self.lam * feature_value, wires=[qubit])

            # First entanglement block: Nearest-neighbor CZ ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # Second entanglement block: CZ gates between qubits that are two positions apart
            for qubit in range(self.n_qubits):
                target_qubit = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, target_qubit])
