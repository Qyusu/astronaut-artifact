import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ParallelParityBasedEntanglementFeatureMap(BaseFeatureMap):
    """Parallel Parity-Based Entanglement Feature Map class.

    This feature map splits an 80-dimensional input into groups that are encoded on individual qubits.
    Each qubit undergoes an RY rotation with an angle given by a fixed linear combination (weighted sum)
    of its assigned features. After local encoding, a series of CNOT gates arranged in a balanced binary
    tree structure entangles the qubits, thereby aggregating pairwise parity information in a logarithmic-depth
    circuit. The default configuration assumes 10 qubits (each receiving 8 features) and a pre-calibrated set
    of scaling factors (beta) for the rotations.

    Attributes:
        n_qubits (int): Number of qubits.
        beta (np.ndarray): Non-trainable scaling factors for the RY rotations, one per qubit.
    """

    def __init__(self, n_qubits: int = 10, beta: np.ndarray = None) -> None:
        """Initialize the Parallel Parity-Based Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            beta (np.ndarray, optional): Scaling factors for the RY rotations. Should be of shape (n_qubits,).
                                         Defaults to None, in which case a default array of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # The input data of length 80 will be evenly divided among the qubits.
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for correct grouping of features.")

        # Set default beta scaling factors if none are provided
        if beta is None:
            self.beta: np.ndarray = np.ones(self.n_qubits)
        else:
            if beta.shape[0] != self.n_qubits:
                raise ValueError("beta must be an array of shape (n_qubits,)")
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of Parallel Parity-Based Entanglement Feature Map.

        The input 80-dimensional vector is divided into n_qubits groups (each of size 80/n_qubits).
        Each qubit is locally encoded with an RY rotation, where the rotation angle is given by the
        product of the scaling factor (beta) and the sum of features in the group. Following this, a
        balanced binary tree entanglement structure is applied via CNOT gates to aggregate parity
        information across groups.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        group_size: int = 80 // self.n_qubits

        # Local encoding: RY rotations on each qubit with angles determined by weighted feature sums
        for qubit in range(self.n_qubits):
            start_index: int = qubit * group_size
            end_index: int = (qubit + 1) * group_size
            group_sum: float = float(np.sum(x[start_index:end_index]))
            angle: float = float(self.beta[qubit] * group_sum)
            qml.RY(phi=angle, wires=[qubit])

        # Entanglement: Build a balanced binary tree structure using CNOT gates
        # The procedure is generic and works for any n_qubits (default is 10).
        leaves = list(range(self.n_qubits))
        while len(leaves) > 1:
            new_leaves = []
            # Pair up adjacent qubits and apply a CNOT gate from the first to the second in each pair
            for i in range(0, len(leaves) - 1, 2):
                control: int = leaves[i]
                target: int = leaves[i + 1]
                qml.CNOT(wires=[control, target])
                new_leaves.append(control)  # Use the first qubit as the representative
            # If there is an odd qubit out, simply carry it to the next level
            if len(leaves) % 2 == 1:
                new_leaves.append(leaves[-1])
            leaves = new_leaves

        # Note: Further error mitigation strategies (e.g., dynamical decoupling) are beneficial on
        # actual hardware but are not implemented here due to limited available PennyLane operations.
