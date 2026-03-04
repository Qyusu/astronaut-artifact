import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Double-Layer Linear Rotation Feature Map.

    In this feature map, the 80-dimensional normalized input is divided into eight blocks of 10 features each.
    Within each block:
      1. A first encoding layer applies single-qubit RY rotations using a scaling factor alpha (α) unique to the block.
      2. An intra-block entanglement is performed via a fixed CNOT ladder acting on the 10 qubits.
      3. A second encoding layer applies additional single-qubit RY rotations using a distinct scaling factor beta (β) for the block.
    Finally, a global entanglement stage using CZ gates consolidates inter-block correlations.

    Args:
        n_qubits (int): Number of qubits. (This design is intended for a 10‑qubit simulator.)
        alpha_factors (np.ndarray, optional): An array of 8 scaling factors for the first rotation layer in each block.
            Defaults to an array of ones.
        beta_factors (np.ndarray, optional): An array of 8 scaling factors for the second rotation layer in each block.
            Defaults to an array of ones.
    """
    def __init__(self, n_qubits: int, alpha_factors: np.ndarray = None, beta_factors: np.ndarray = None) -> None:
        """Initialize the Double-Layer Linear Rotation Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            alpha_factors (np.ndarray, optional): Scaling factors for the first rotation layer (one per block).
            beta_factors (np.ndarray, optional): Scaling factors for the second rotation layer (one per block).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # This feature map is designed for 10 qubits; warn if another number is supplied.
        if n_qubits != 10:
            print(f"Warning: The Double-Layer Linear Rotation Feature Map is designed for 10 qubits, got {n_qubits}.")

        # Set predetermined scaling factors for each of the 8 blocks (default = 1.0 for each block)
        if alpha_factors is None:
            self.alpha_factors = np.ones(8)
        else:
            if len(alpha_factors) != 8:
                raise ValueError("alpha_factors must be an array of length 8.")
            self.alpha_factors = alpha_factors

        if beta_factors is None:
            self.beta_factors = np.ones(8)
        else:
            if len(beta_factors) != 8:
                raise ValueError("beta_factors must be an array of length 8.")
            self.beta_factors = beta_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Double-Layer Linear Rotation Feature Map.

        The input 80-dimensional vector is segmented into 8 blocks of 10 features each. For every block:
          1. The first layer encodes the block's features via single-qubit RY rotations using a scaling factor α.
          2. A fixed CNOT ladder creates intra-block entanglement across the 10 qubits.
          3. A second layer encodes the same features via single-qubit RY rotations using a scaling factor β.
        After processing all blocks, a global entanglement layer using CZ gates consolidates correlations among qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != 80:
            raise ValueError("Input feature vector x must have 80 features.")

        # Process each of the 8 blocks
        for l in range(8):
            start_idx = l * 10  # Compute the starting index for block l

            # ----- First Encoding Layer: RY rotations with scaling factor alpha -----
            for j in range(10):
                angle = self.alpha_factors[l] * x[start_idx + j]
                qml.RY(phi=angle, wires=[j])

            # ----- Intra-block Entanglement: Apply a fixed CNOT ladder -----
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # ----- Second Encoding Layer: Additional RY rotations with scaling factor beta -----
            for j in range(10):
                angle = self.beta_factors[l] * x[start_idx + j]
                qml.RY(phi=angle, wires=[j])

            # ----- Optional: Error Mitigation Placeholder (e.g., using Identity gates) -----
            for i in range(self.n_qubits):
                qml.Identity(wires=[i])

        # ----- Global Entanglement: Use CZ gates to consolidate inter-block correlations -----
        # Example pattern: pair qubits 0-4 with qubits 5-9
        for i in range(self.n_qubits // 2):
            qml.CZ(wires=[i, i + (self.n_qubits // 2)])

        # End of feature map circuit construction
