import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ModularInterleavedFeatureMapWithChainEntanglement(BaseFeatureMap):
    """
    Modular Interleaved Feature Map with Chain Entanglement.

    This feature map distributes an 80-dimensional input vector among the qubits using a modulo-based
    assignment. For a system with n_qubits (default 10), each qubit j receives features:
         x[j], x[j+n_qubits], x[j+2*n_qubits], ..., x[j+(group_size-1)*n_qubits]
    where group_size = 80 // n_qubits. 
    On each qubit, the assigned features are sequentially encoded using rotation gates that alternate
    between RX and RZ. The rotation angle for each feature is given by a fixed linear function:
         angle = gamma[k] * x[index]
    where gamma is a predetermined vector of scaling parameters (with length equal to group_size).
    After the local rotations, a chain entanglement layer is applied via controlled-Z (CZ) gates in a cyclic
    (closed chain) fashion, i.e., each qubit is entangled with its neighbor (and the last qubit is
    entangled with the first).
    """

    def __init__(self, n_qubits: int = 10, gamma: np.ndarray = None) -> None:
        """
        Initialize the Modular Interleaved Feature Map with Chain Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. The input dimension is assumed
                to be 80 and must be divisible by n_qubits.
            gamma (np.ndarray, optional): A 1D numpy array of length (80 // n_qubits) containing the fixed
                scaling coefficients for the rotation angles. If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // self.n_qubits  # Number of features per qubit

        # Initialize gamma coefficients; expected shape is (group_size,)
        if gamma is None:
            self.gamma = np.ones((self.group_size,))
        else:
            if gamma.shape[0] != self.group_size:
                raise ValueError(f"gamma must be of length {self.group_size} (one coefficient per feature assigned to a qubit).")
            self.gamma = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Modular Interleaved Feature Map with Chain Entanglement.

        The input vector x (of length 80) is distributed across qubits using a modulo operation. For each qubit,
        a sequence of 8 rotation gates is applied, alternating between RX and RZ. The rotation angle for each gate
        is computed as gamma[k] multiplied by the appropriate feature value. Finally, a cyclic chain of CZ gates
        entangles the qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Apply local rotations on each qubit using modulo-based feature assignment
        for j in range(self.n_qubits):
            # Each qubit j gets features: x[j], x[j+n_qubits], x[j+2*n_qubits], ...
            for k in range(self.group_size):
                feature_index = j + self.n_qubits * k
                angle = self.gamma[k] * x[feature_index]

                # Alternate between RX and RZ rotations
                # First rotation (k=0) -> RX, second (k=1) -> RZ, third (k=2) -> RX, etc.
                if k % 2 == 0:
                    qml.RX(phi=angle, wires=[j])
                else:
                    qml.RZ(phi=angle, wires=[j])

        # Apply a chain entanglement layer with CZ gates in a closed (cyclic) chain
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
