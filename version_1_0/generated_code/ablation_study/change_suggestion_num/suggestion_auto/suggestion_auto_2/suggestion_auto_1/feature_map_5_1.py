import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Above are the default imports. DO NOT REMOVE THEM.
# New imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Modest Overlap Ladder Feature Map with Qubit-Specific Scaling (Trial 5)

    This feature map encodes an 80-dimensional PCA-reduced MNIST sample by dividing it into 10 primary non-overlapping
    blocks of 8 features each, with each block assigned to a distinct qubit. Qubit 1 (first qubit) applies a fixed rotation
    sequence:
        RX, RY, RZ, RX, RY, RZ, RX, RY
    For qubits 2 to 10, an additional RZ rotation is applied at the beginning to encode the first feature of the previous block.
    In these qubits the subsequent rotation sequence is the same as qubit 1. Each rotation angle is computed as:
        angle = beta_q * 2π * (feature value),
    where beta_q is a fixed, qubit-specific scaling factor. 

    After the feature encoding, a ladder entanglement is applied via sequential CNOT gates:
        CNOT(1,2), CNOT(2,3), ..., CNOT(9,10), followed by a cyclic entanglement CNOT(10,1).

    This construction combines robust local feature encoding with controlled cross-block interactions to better capture
    class-relevant correlations.
    """

    def __init__(self, n_qubits: int, beta_list: list = None) -> None:
        """
        Initialize the Modest Overlap Ladder Feature Map with Qubit-Specific Scaling.

        Args:
            n_qubits (int): Number of qubits. For this design, it should match the number of primary blocks (10 for an 80-d input).
            beta_list (list, optional): List of scaling factors, one per qubit. If not provided, defaults to 1.0 for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # If beta_list is not provided, set all scaling factors to 1.0
        if beta_list is None:
            self.beta_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have a scaling factor for each qubit (length equal to n_qubits)")
            self.beta_list = beta_list
        
        # Define the fixed main rotation sequence for encoding (8 rotations):
        # Order: RX, RY, RZ, RX, RY, RZ, RX, RY
        self.main_rotation_sequence = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Modest Overlap Ladder Feature Map with Qubit-Specific Scaling (Trial 5).

        The 80-dimensional input is divided into 10 non-overlapping blocks of 8 features each. For qubit 1 (wire 0), the encoding
        applies the main rotation sequence using the 8 features from the first block:
            RX(β_1 * 2π * x[0]), RY(β_1 * 2π * x[1]), RZ(β_1 * 2π * x[2]), RX(β_1 * 2π * x[3]),
            RY(β_1 * 2π * x[4]), RZ(β_1 * 2π * x[5]), RX(β_1 * 2π * x[6]), RY(β_1 * 2π * x[7]).

        For qubits 2 to 10 (wires 1 to 9), an additional initial RZ rotation is applied with angle computed from the first feature
        of the previous block. Then, the main rotation sequence is applied using the corresponding block of 8 features.
        Each rotation angle is given by (β_q * 2π * feature_value), where β_q is the qubit-specific scaling factor.

        Finally, a ladder entanglement is applied by sequentially connecting qubits:
            CNOT(0,1), CNOT(1,2), ..., CNOT(8,9) and a cyclic CNOT between qubit 10 and qubit 1, i.e., CNOT(9,0).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Calculate the expected number of features
        expected_features = self.n_qubits * 8  # For 10 qubits, expected_features = 80
        
        # If the input vector does not have exactly the expected number of features, pad with zeros or truncate as needed
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]
        
        # Encode each qubit's features
        for qubit in range(self.n_qubits):
            scaling = self.beta_list[qubit]
            if qubit == 0:
                # For qubit 1 (wire 0), use the first block of 8 features
                block = x[0:8]
                for idx, rotation_gate in enumerate(self.main_rotation_sequence):
                    angle = scaling * 2 * np.pi * block[idx]
                    rotation_gate(phi=angle, wires=[qubit])
            else:
                # For qubits 2 to 10 (wires 1 to n_qubits-1)
                # Apply an extra RZ rotation with the first feature of the previous block
                extra_feature = x[8 * (qubit - 1)]
                extra_angle = scaling * 2 * np.pi * extra_feature
                qml.RZ(phi=extra_angle, wires=[qubit])
                
                # Then apply the main rotation sequence using the corresponding block
                start_idx = 8 * qubit
                block = x[start_idx:start_idx + 8]
                for idx, rotation_gate in enumerate(self.main_rotation_sequence):
                    angle = scaling * 2 * np.pi * block[idx]
                    rotation_gate(phi=angle, wires=[qubit])
        
        # Apply ladder entanglement: sequential CNOT gates connecting qubits 1->2, 2->3, ..., 9->10
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        
        # Add cyclic entanglement from the last qubit back to the first qubit
        qml.CNOT(wires=[self.n_qubits - 1, 0])
