import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Layered RY-Cyclic CZ with Inter-Group Entanglement feature map.

    In this design, the 80 features are divided into groups each of size equal to the number of qubits.
    For each group, every qubit is rotated about the Y-axis by an angle of (pi * feature_value).
    Then, a cyclic entanglement layer is applied by performing controlled-Z (CZ) gates between adjacent qubits in a ring.
    To simulate inter-group entanglement between consecutive groups, after every group (except the last),
    an additional layer of CZ gates is applied between paired qubits. The pairing is chosen by taking the first half
    of the qubits and pairing each with the corresponding qubit in the second half. 
    This implementation reuses the same set of qubits (data re-uploading), and although the original design
    assumes independent groups (as if using more qubits), it is adapted here to run on a 10-qubit simulator.

    Args:
        n_qubits (int): Number of qubits available for the circuit (here, 10 in our simulator).
        ry_factor (float, optional): Scaling factor for the RY rotations. Defaults to np.pi.
    """

    def __init__(self, n_qubits: int, ry_factor: float = np.pi) -> None:
        """
        Initialize the Layered RY-Cyclic CZ with Inter-Group Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits.
            ry_factor (float, optional): Scaling factor for the rotations (default is np.pi).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.ry_factor: float = ry_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.
        The 80-dimensional input vector x is divided into groups of size n_qubits.
        For each group, RY rotations and cyclic intra-group entanglement via CZ gates are applied.
        Between consecutive groups, an inter-group entanglement layer is applied by pairing qubits
        from the first half with qubits from the second half.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        num_features: int = x.shape[0]
        # Ensure that the number of features is an integer multiple of the number of qubits
        if num_features % self.n_qubits != 0:
            raise ValueError("The number of features must be a multiple of the number of qubits")

        n_groups: int = num_features // self.n_qubits

        # Loop over each group
        for g in range(n_groups):
            # Apply single-qubit RY rotations for the current group
            for i in range(self.n_qubits):
                feature_index = g * self.n_qubits + i
                feature_val: float = x[feature_index]
                qml.RY(phi=self.ry_factor * feature_val, wires=[i])

            # Apply cyclic intra-group entanglement: CZ gates in a ring topology
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

            # Apply inter-group entanglement between consecutive groups
            # This layer is applied after each group except the last
            if g < n_groups - 1:
                # Pair qubits from the first half with the corresponding qubits in the second half
                half: int = self.n_qubits // 2
                for i in range(half):
                    partner: int = i + half
                    qml.CZ(wires=[i, partner])

        # End of the feature map circuit
        return
