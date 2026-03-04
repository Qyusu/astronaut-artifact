import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class LayeredRotationalEntanglementFeatureMap(BaseFeatureMap):
    """Layered Rotational Entanglement Feature Map.
    
    This feature map divides an 80-dimensional input into n_qubits equal groups (default 10 groups,
    each with 8 features). For each qubit, it applies a series of RY rotations with angles 2π*x for each
    feature in its group. After the local rotations, a ring entanglement layer is applied using CNOT
    gates connecting each qubit to its neighbor (with periodic boundary conditions).
    
    The overall circuit is given by:
    \Phi(x) = \prod_{l=1}^{L} \Big( \left[\bigotimes_{j=1}^{n_qubits} \prod_{r=1}^{group_size} RY(2\pi\, x_{group_index})\right] \cdot E_{ring}\Big)|0\rangle
    where E_{ring} = \prod_{j=1}^{n_qubits} CNOT(j, j+1) with the (n_qubits)th qubit entangled with the first.
    
    Note: It is assumed that the input x has dimension n_qubits * group_size (default 10 * 8 = 80).
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2) -> None:
        """Initialize the Layered Rotational Entanglement Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of repetition layers. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the layered rotational entanglement feature map.
        
        The input x is divided into n_qubits groups. For each qubit, a series of RY rotations encoding the
        8 features assigned to that qubit is applied. Then, a ring entanglement layer with CNOT gates
        is applied. These layers are repeated self.reps times.
        
        Args:
            x (np.ndarray): Input data with shape (n_qubits * group_size, ). For the default configuration,
                            the shape is (80,).
        """
        # Determine the number of features per qubit group. For default settings, this should be 8.
        group_size: int = x.shape[0] // self.n_qubits

        # Repeat the layered structure for the specified number of repetitions.
        for layer in range(self.reps):
            # Local rotational encoding for each qubit
            for qubit in range(self.n_qubits):
                # Each qubit receives group_size rotations corresponding to its subset of features
                for r in range(group_size):
                    # Calculate the angle as 2π times the corresponding feature value
                    angle: float = 2 * np.pi * x[qubit * group_size + r]
                    qml.RY(phi=angle, wires=[qubit])

            # Apply a ring entanglement layer using CNOT gates with periodic boundary conditions
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
