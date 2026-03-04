import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class DIREFMFeatureMap(BaseFeatureMap):
    """Distributed Interleaved Rotational and Entangling Feature Map (DIREFM).

    This feature map partitions the 80-dimensional PCA-reduced input into blocks assigned to
    individual qubits. For each qubit, an alternating sequence of single-qubit rotation gates
    (RY, RX, and RZ) is applied where each rotation angle is 2π times the corresponding feature
    value. Afterwards, an entangling layer is added in a cyclic manner using a ring of CNOT gates
    and controlled-RZ (CRZ) gates. The phase for each CRZ gate is computed as 2π times the average
    of the features in the corresponding block.
    
    Note that while this design does not depend on the number of qubits, it is intended to be
    executed on a 10-qubit simulator (each qubit receives 8 features from the 80-dimensional input).
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the DIREFM feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Determine block size based on 80 input features divided evenly among qubits.
        self.block_size: int = 80 // n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DIREFM feature map.
        
        This method partitions the input vector into blocks. On each qubit, an alternating
        sequence of RY, RX, and RZ gates is applied with rotation angles computed as 2π * feature value.
        Then, a cyclic entangling layer is applied using CNOT and CRZ gates with phase computed as
        2π times the average of the block features.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Verify that the input length is divisible by the number of qubits.
        if len(x) % self.n_qubits != 0:
            raise ValueError("Input vector length must be divisible by the number of qubits.")

        # Local rotation layer: encode features via single-qubit rotations.
        for qubit in range(self.n_qubits):
            # Extract the block of features corresponding to the current qubit.
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]

            # Apply an alternating sequence of rotation gates on this qubit.
            for idx, feature in enumerate(block):
                angle = 2 * np.pi * feature  # Map feature value to rotation angle.
                if idx % 3 == 0:
                    qml.RY(phi=angle, wires=qubit)
                elif idx % 3 == 1:
                    qml.RX(phi=angle, wires=qubit)
                elif idx % 3 == 2:
                    qml.RZ(phi=angle, wires=qubit)

        # Entanglement layer: apply a ring of CNOT and CRZ gates to connect qubits.
        for qubit in range(self.n_qubits):
            # Determine the next qubit in a cyclic fashion.
            next_qubit = (qubit + 1) % self.n_qubits
            
            # Re-extract the block for the current qubit to compute the entangling parameter.
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]
            avg_feature = np.mean(block)
            ent_angle = 2 * np.pi * avg_feature
            
            # Apply a CNOT gate followed by a controlled-RZ gate between the current qubit and the next.
            qml.CNOT(wires=[qubit, next_qubit])
            qml.CRZ(phi=ent_angle, wires=[qubit, next_qubit])