import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Uniform Block Rotation with Enhanced Global Entanglement feature map.

    This feature map encodes an 80-dimensional input vector into a 10-qubit circuit by first
    partitioning the input data into blocks. For a 10-qubit device, the 80 input features are
    uniformly split into 10 blocks of 8 features each. For each block (corresponding to a qubit),
    every feature is linearly scaled by 2π and a fixed coefficient α (simulating PCA explained
    variance for that block). The scaled values are embedded via sequential R_y rotations on the
    corresponding qubit. Although the idea envisions a local entanglement layer (a CNOT ladder) within
    each block, in this implementation each block is encoded on a single qubit so that stage is omitted.
    Instead, a subsequent enhanced global entanglement layer is applied: a fixed ring of Controlled-Z
    gates connects a predetermined selection of qubits (those with the highest α values) to capture
    inter-block correlations and better reflect hardware connectivity constraints.

    Formula (adapted for 10 qubits):
      For each qubit j (0 <= j < 10):
          For each feature in block j:
              Apply R_y(2π · α_j · x_feature) on qubit j
      Then, for selected qubits (based on highest α values), apply a CZ-ring:
          CZ between successive selected qubits and a closing CZ from the last to the first.

    Args:
        n_qubits (int): Number of qubits, here intended to be 10 for the simulator.
        total_features (int): Total dimensionality of the input (default 80).
        global_entanglement_count (int): Number of qubits (blocks) to participate in the global entanglement
                                           stage (default 4).
    """

    def __init__(self, n_qubits: int, total_features: int = 80, global_entanglement_count: int = 4) -> None:
        """Initialize the Uniform Block Rotation with Enhanced Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits available in the circuit. For this design, typically 10.
            total_features (int): Dimensionality of the input data (default 80).
            global_entanglement_count (int): Number of qubits to use for the global entanglement stage (default 4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.global_entanglement_count: int = global_entanglement_count

        # Ensure that the input features can be evenly split among the qubits
        if self.total_features % self.n_qubits != 0:
            raise ValueError(f"total_features ({self.total_features}) must be divisible by n_qubits ({self.n_qubits}).")

        # Compute the block size: number of features per qubit
        self.block_size: int = self.total_features // self.n_qubits  

        # Fixed coefficients α for each block, simulating PCA explained variance.
        # For demonstration, we generate descending coefficients from 1.0 to 0.5 over the qubits.
        self.alpha: np.ndarray = np.linspace(1.0, 0.5, self.n_qubits)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80-dimensional input vector is partitioned into blocks assigned to each qubit. For each qubit,
        features within its corresponding block are scaled by 2π times a fixed coefficient α and embedded
        using sequential R_y rotations. A global entanglement layer is then applied by connecting a selected
        subset of qubits (with the highest α values) in a ring via Controlled-Z gates.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Data embedding: process each block corresponding to a qubit
        for j in range(self.n_qubits):
            start_index: int = j * self.block_size
            end_index: int = (j + 1) * self.block_size
            block_features: np.ndarray = x[start_index:end_index]

            # For each feature in the block, apply an R_y rotation on qubit j.
            # Sequential rotations on the same qubit linearly add up.
            for feature_value in block_features:
                angle: float = 2 * np.pi * self.alpha[j] * feature_value
                qml.RY(phi=angle, wires=[j])

        # Global entanglement layer: connect a selected subset of qubits in a ring.
        # Select qubits with the highest α values. Since self.alpha is descending, we select the first few qubits.
        num_selected: int = min(self.n_qubits, self.global_entanglement_count)
        selected_qubits = list(range(num_selected))

        # Apply a ring of Controlled-Z gates among the selected qubits
        if len(selected_qubits) > 1:
            for i in range(len(selected_qubits) - 1):
                qml.CZ(wires=[selected_qubits[i], selected_qubits[i + 1]])
            # Close the ring
            qml.CZ(wires=[selected_qubits[-1], selected_qubits[0]])
