import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class EnhancedCrossReuploadingGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Enhanced Cross-Reuploading Global Entanglement Feature Map
    
    This feature map encodes an 80-dimensional input by dividing it into 8 blocks
    of 10 features each. For each of 4 layers (each layer comprising 2 reuploading blocks),
    each qubit undergoes an R_z rotation with angle 2πx and an R_y rotation with angle πx.
    Following the reuploading layers, a dual entanglement stage is applied:
      1. A ring entanglement using CZ gates between neighboring qubits.
      2. A global entanglement using CZ gates between each qubit and its diametrically opposite partner.
    The circuit architecture is hardware-efficient and designed to capture both local and global correlations.

    Note: The input x is assumed to be an 80-dimensional vector with values normalized in [0,1].
    The number of qubits should be set to 10 when executing on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, reps: int = 4) -> None:
        """
        Initialize the Enhanced Cross-Reuploading Global Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input encoding).
            reps (int, optional): Number of reuploading layers. Each layer uses 2 blocks of rotations.
                Total input features required = 2 * reps * n_qubits. Default is 4, corresponding to 80 features.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Enhanced Cross-Reuploading Global Entanglement Feature Map.

        The circuit is constructed as follows:
          - The 80-dimensional input is divided into 2 * reps blocks (each with n_qubits entries).
          - For each repetition, two reuploading layers are applied where each qubit is rotated
            with R_z(2π*x) and R_y(π*x) using the corresponding block of features.
          - An entanglement stage is then applied consisting of a CZ ring connecting neighboring
            qubits and a secondary CZ entanglement connecting each qubit with its diametrically opposed partner.

        Args:
            x (np.ndarray): Input feature vector, expected shape (2 * reps * n_qubits,).
        """
        # Check input dimension
        expected_features = 2 * self.reps * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector must have {expected_features} elements, but got {x.shape[0]}.")

        # Loop over each repetition layer
        for rep in range(self.reps):
            # Calculate block indices
            block1_start = rep * 2 * self.n_qubits        # first block of rotations
            block2_start = block1_start + self.n_qubits      # second block of rotations
            
            # First reuploading block
            for i in range(self.n_qubits):
                angle_rz = 2 * np.pi * x[block1_start + i]  # R_z rotation angle
                angle_ry = np.pi * x[block1_start + i]        # R_y rotation angle
                qml.RZ(phi=angle_rz, wires=[i])
                qml.RY(phi=angle_ry, wires=[i])
            
            # Second reuploading block
            for i in range(self.n_qubits):
                angle_rz = 2 * np.pi * x[block2_start + i]  # R_z rotation angle
                angle_ry = np.pi * x[block2_start + i]        # R_y rotation angle
                qml.RZ(phi=angle_rz, wires=[i])
                qml.RY(phi=angle_ry, wires=[i])

            # Entanglement Stage
            # 1. Local entanglement: CZ ring connecting each qubit with its neighbor
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_qubit])
            
            # 2. Global entanglement: Each qubit entangled with its diametrically opposite partner.
            # For an even number of qubits, loop over half the qubits to avoid duplicate gates.
            for i in range(self.n_qubits // 2):
                opposite = (i + self.n_qubits // 2) % self.n_qubits
                qml.CZ(wires=[i, opposite])
