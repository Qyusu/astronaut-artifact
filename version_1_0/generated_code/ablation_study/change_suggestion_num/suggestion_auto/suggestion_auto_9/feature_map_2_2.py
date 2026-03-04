import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Seed feature map class implementing the Global Enhanced Projection with Adaptive Scaling and Hybrid Entanglement.

    In this design, the 80-dimensional input x is linearly projected onto each of the 10 qubits using a fixed weight
    matrix W. For qubit i, the rotation angle is computed as:
        φ_i = (Σ_j W[i, j] * x[j]) / σ_i,
    where σ_i is a precomputed scaling factor for that qubit. The angle φ_i drives sequential R_z and R_y rotations on the
    corresponding qubit, thereby embedding classical information into quantum states. 

    Following the data encoding, a two-stage entanglement process is applied:
      1. Ladder entanglement layer: nearest neighbor qubits are entangled using CNOT gates, promoting local correlations.
      2. Star entanglement layer: a central qubit (qubit 0) is entangled with all other qubits using controlled-Z gates to capture
         global interactions.
    """

    def __init__(self, n_qubits: int, W: np.ndarray = None, scaling_factors: np.ndarray = None) -> None:
        """
        Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for execution on the simulator).
            W (np.ndarray, optional): A fixed weight matrix of shape (n_qubits, 80) for linear projection. If not provided,
                                        defaults to a matrix of ones.
            scaling_factors (np.ndarray, optional): Precomputed scaling factors for each qubit as a vector of length n_qubits.
                                                    If not provided, defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set the weight matrix W
        if W is None:
            # Default weight matrix: ones (could be replaced with a precomputed matrix)
            self.W = np.ones((n_qubits, 80))
        else:
            if W.shape != (n_qubits, 80):
                raise ValueError("Weight matrix W must have shape (n_qubits, 80)")
            self.W = W

        # Set the scaling factors σ_i for each qubit
        if scaling_factors is None:
            # Default scaling factors: ones (could be replaced with precomputed variances)
            self.scaling_factors = np.ones(n_qubits)
        else:
            if scaling_factors.shape != (n_qubits,):
                raise ValueError("Scaling factors must be a vector of length equal to n_qubits")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The circuit performs the following steps:
          1. For each qubit i, a linear projection is performed using the weight matrix W:
             φ_i = (Σ_j W[i, j] * x[j]) / σ_i.
          2. The qubit i encodes the computed angle φ_i using sequential R_z and R_y rotations.
          3. A ladder entanglement layer is applied using CNOT gates between nearest neighbor qubits.
          4. A star entanglement layer follows, where qubit 0 (central qubit) is entangled with all other qubits via CZ gates.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")

        # Data encoding: Apply rotations on each qubit based on linear projection
        for i in range(self.n_qubits):
            # Compute the rotation angle φ_i for qubit i
            phi_i = (np.sum(self.W[i] * x)) / self.scaling_factors[i]

            # Apply R_z rotation with the computed angle
            qml.RZ(phi=phi_i, wires=[i])
            # Apply R_y rotation with the computed angle
            qml.RY(phi=phi_i, wires=[i])

        # Ladder entanglement layer: nearest-neighbor entanglement using CNOT gates
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

        # Star entanglement layer: entangle central qubit (qubit 0) with all other qubits using CZ gates
        for i in range(1, self.n_qubits):
            qml.CZ(wires=[0, i])
