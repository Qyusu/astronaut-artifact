import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Above are the default imports. DO NOT REMOVE THEM.
# New imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Alternating Rotation Ladder-Cyclic Feature Map with Qubit-Specific Scaling (Trial 5)

    This feature map encodes an 80-dimensional PCA-reduced vector by dividing it into 10 non-overlapping
    blocks of 8 features, each exclusively allocated to one qubit. To break potential symmetry and
    enrich the quantum state representation, the rotation sequence alternates based on the qubit index:

      - For odd-indexed qubits (q = 1, 3, 5, ... corresponding to wires 0, 2, 4, ...): 
          The rotation order is: RX, RY, RZ, RX, RY, RZ, RX, RY
      - For even-indexed qubits (q = 2, 4, 6, ... corresponding to wires 1, 3, 5, ...):
          The rotation order is: RY, RZ, RX, RY, RZ, RX, RY, RZ

    Each rotation angle is computed as:
        angle = β_q * 2π * (feature value)
    where β_q is a pre-calibrated, qubit-specific scaling factor. 

    After the local feature encoding, the circuit applies a ladder entanglement using sequential CNOT gates:
        CNOT(0,1), CNOT(1,2), ..., CNOT(8,9) with an additional cyclic connection CNOT(9,0).

    This design is built for a 10-qubit simulator but the construction does not inherently depend on the number
    of qubits (provided the input dimension is adjusted accordingly).
    """

    def __init__(self, n_qubits: int, beta_list: list = None) -> None:
        """
        Initialize the Alternating Rotation Ladder-Cyclic Feature Map with Qubit-Specific Scaling.

        Args:
            n_qubits (int): Number of qubits. For this design, the 80-d input assumes 10 qubits (10 blocks of 8 features),
                            but the design can be generalized.
            beta_list (list, optional): List of qubit-specific scaling factors. If not provided, each qubit's scaling
                                          factor defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set qubit-specific scaling factors; each beta_q is pre-calibrated offline.
        if beta_list is None:
            self.beta_list = [1.0 for _ in range(n_qubits)]
        else:
            if len(beta_list) != n_qubits:
                raise ValueError("beta_list must have a scaling factor for each qubit (length equal to n_qubits)")
            self.beta_list = beta_list
        
        # Define the rotation sequences for odd and even qubits (using 0-indexing):
        # For qubits corresponding to odd q values (wires 0, 2, 4, ...): use [RX, RY, RZ, RX, RY, RZ, RX, RY]
        self.rotation_sequence_odd = [qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY]
        # For qubits corresponding to even q values (wires 1, 3, 5, ...): use [RY, RZ, RX, RY, RZ, RX, RY, RZ]
        self.rotation_sequence_even = [qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ, qml.RX, qml.RY, qml.RZ]
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Alternating Rotation Ladder-Cyclic Feature Map with Qubit-Specific Scaling (Trial 5).

        The input 80-dimensional vector is divided into 10 non-overlapping blocks (one per qubit) of 8 features each.
        For each qubit, the corresponding block of 8 features is used to apply a sequence of rotations with angles computed as
            angle = β_q * 2π * (feature value),
        where β_q is a qubit-specific scaling factor. The rotation sequence alternates as follows:
          - For qubit index 0, 2, 4, ... (odd q's): apply rotations in the order [RX, RY, RZ, RX, RY, RZ, RX, RY]
          - For qubit index 1, 3, 5, ... (even q's): apply rotations in the order [RY, RZ, RX, RY, RZ, RX, RY, RZ]

        After the rotation layer, entanglement is introduced via a ladder circuit using sequential CNOT gates:
            CNOT(0,1), CNOT(1,2), ..., CNOT(8,9) and a cyclic entanglement CNOT(9,0).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8  # For 10 qubits, expected_features = 80
        
        # Ensure the input vector has the correct dimension; pad with zeros or truncate if necessary
        if x.shape[0] < expected_features:
            pad_length = expected_features - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > expected_features:
            x = x[:expected_features]
        
        # Encode features for each qubit
        for qubit in range(self.n_qubits):
            scaling = self.beta_list[qubit]
            start_idx = qubit * 8
            block = x[start_idx:start_idx + 8]
            
            # Select rotation sequence based on qubit index (using 0-indexing):
            # if (qubit % 2 == 0) then it corresponds to odd q (q=1,3,5,...) and vice versa
            if qubit % 2 == 0:
                rotation_sequence = self.rotation_sequence_odd
            else:
                rotation_sequence = self.rotation_sequence_even
            
            # Apply the chosen sequence of rotations to the qubit
            for i, rotation_gate in enumerate(rotation_sequence):
                angle = scaling * 2 * np.pi * block[i]
                rotation_gate(phi=angle, wires=[qubit])
        
        # Apply ladder entanglement: sequential CNOT gates connecting qubits 0->1, 1->2, ..., 8->9
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        
        # Apply cyclic entanglement: CNOT from the last qubit (wire 9) back to the first (wire 0)
        qml.CNOT(wires=[self.n_qubits - 1, 0])
