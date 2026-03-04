import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# New imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Seed feature map class implementing the Overlapping Blocks with Dual-Phase Entanglement.

    In this design, the 80-dimensional PCA-reduced MNIST data is segmented so that each of the 10 qubits
    receives a primary block of 8 sequential features along with 2 additional overlapping features from
    adjacent groups (with appropriate boundary adjustments). The encoding on each qubit is performed by
    applying alternating R_z and R_y rotations with fixed scaling factors for the primary block (beta
    and alpha) and separately for the overlapping regions (beta_prime and alpha_prime).
    After local encoding, a two-phase entanglement strategy is applied:
      1. A cyclic ring entanglement using CNOT gates (local interactions).
      2. A fully-connected entanglement layer using controlled-Z gates (global correlations).
    """
    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 1.0, 
                 alpha_prime: float = 0.3, beta_prime: float = 0.8) -> None:
        """
        Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            alpha (float): Scaling factor for R_y rotations on primary block features (default: 0.5).
            beta (float): Scaling factor for R_z rotations on primary block features (default: 1.0).
            alpha_prime (float): Scaling factor for R_y rotations on overlapping features (default: 0.3).
            beta_prime (float): Scaling factor for R_z rotations on overlapping features (default: 0.8).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create quantum circuit of feature map.
        The 80-dimensional input x is segmented into 10 blocks. Each qubit i encodes its primary block of 8
        sequential features along with 2 overlapping features from adjacent blocks. After data encoding with
        alternating R_z and R_y rotations, two sequential entanglement layers are applied:
          1. A cyclic ring of CNOT gates.
          2. A fully-connected layer of controlled-Z gates.

        Args:
            x (np.ndarray): Input data of shape (80,), typically representing PCA-reduced MNIST image data.
        """
        # Check that the input has exactly 80 features
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")

        # Data encoding: loop over each qubit (expected 10 qubits)
        for i in range(self.n_qubits):
            # Define primary block indices for qubit i: 8 sequential features
            primary_start = i * 8
            primary_end = primary_start + 8
            primary_indices = list(range(primary_start, primary_end))

            # Apply rotations for primary block features: alternating R_z and R_y
            for j in primary_indices:
                qml.RZ(phi=self.beta * float(x[j]), wires=[i])
                qml.RY(phi=self.alpha * float(x[j]), wires=[i])

            # Determine overlapping indices based on the qubit position
            if i == 0:
                # For the first qubit, no left neighbor is available;
                # use the first two features of the next block as overlapping features
                overlap_indices = [8, 9]
            elif i == self.n_qubits - 1:
                # For the last qubit, use the last two features of the previous block
                overlap_indices = [(i - 1) * 8 + 6, (i - 1) * 8 + 7]
            else:
                # For middle qubits, use one overlapping feature from the previous block and one from the next block
                overlap_indices = [i * 8 - 1, (i + 1) * 8]

            # Apply rotations for overlapping features using different scaling factors
            for k in overlap_indices:
                qml.RZ(phi=self.beta_prime * float(x[k]), wires=[i])
                qml.RY(phi=self.alpha_prime * float(x[k]), wires=[i])

        # First phase entanglement: Cyclic ring entanglement with CNOT gates
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])

        # Second phase entanglement: Fully-connected entanglement using controlled-Z gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
