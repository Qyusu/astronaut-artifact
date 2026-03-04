import math
import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RoundRobinQubitOffsetButterflyFeatureMap(BaseFeatureMap):
    """Round-Robin with Qubit-Offset and Butterfly Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional input into a quantum state on n_qubits qubits.
    The encoding is performed in a round-robin fashion where, for qubit q (with q = 1,...,n_qubits),
    the features are assigned as x[q], x[q + n_qubits], x[q + 2*n_qubits], ..., x[q + 7*n_qubits].
    Each feature is embedded by applying a rotation gate with an angle of π·x.
    The rotation axes are chosen in a cyclic order (Rx, Ry, Rz) but shifted by an offset unique to each qubit.
    In particular, for qubit q (1-indexed) and its j-th rotation (with j = 1,...,8), the rotation
    axis is determined by (j + q) mod 3 as follows:
      - If (j + q) mod 3 == 1: apply RX
      - If (j + q) mod 3 == 2: apply RY
      - If (j + q) mod 3 == 0: apply RZ
    
    After data encoding, a ring-based local entanglement layer is applied via CNOT gates connecting
    each qubit to its neighbor. Finally, global entanglement is achieved with a butterfly-pattern layer
    constructed using CZ gates in a hierarchical (bitwise-XOR) pairing pattern.

    Note:
      - It is assumed that the input feature vector x (of length 80) has been pre-normalized to [0, 1].
      - The design is general, but for 80 input features, n_qubits is expected to be 10.
    """
    
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Round-Robin Qubit-Offset Butterfly Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For 80 input features, n_qubits should typically be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = 80
        if self.total_features % self.n_qubits != 0:
            raise ValueError(f"Total features ({self.total_features}) must be divisible by number of qubits ({self.n_qubits}).")
        # Each qubit will be responsible for an equal number of features
        self.features_per_qubit: int = self.total_features // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Round-Robin with Qubit-Offset and Butterfly Global Entanglement feature map.
        
        The circuit comprises three main parts:
          1. Data Encoding: Each qubit q is assigned a round-robin set of features:
                 x[q], x[q + n_qubits], ..., x[q + (features_per_qubit-1)*n_qubits]
             Each feature is encoded via a rotation gate with angle π·x and an axis determined by:
                 axis = RX if (j + q) mod 3 == 1,
                        RY if (j + q) mod 3 == 2,
                        RZ if (j + q) mod 3 == 0,
             where j is the (1-indexed) rotation count for that qubit and q is taken as (qubit index + 1).
          2. Local Entanglement: A ring of CNOT gates connects each qubit to its immediate neighbor,
             with the last qubit entangled back to the first.
          3. Global Entanglement (Butterfly Pattern): A butterfly-pattern entanglement layer
             is implemented by organizing CZ gates in several stages using a bitwise-XOR scheme.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,). Expected to be normalized to [0, 1].
        """
        # Check input dimensionality
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input feature vector must have {self.total_features} features, but got {x.shape[0]}")
        
        # Ensure features are within [0, 1]
        x = np.clip(x, 0.0, 1.0)
        
        # Data Encoding: For each qubit, embed its assigned features using rotated gates
        for qubit in range(self.n_qubits):
            for k in range(self.features_per_qubit):
                feature_index = qubit + k * self.n_qubits  # round-robin assignment
                angle = np.pi * x[feature_index]
                # Determine rotation axis based on (j + q) mod 3, where j = k+1 and q = qubit+1
                rotation_selector = ((k + 1) + (qubit + 1)) % 3
                if rotation_selector == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif rotation_selector == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:  # rotation_selector == 0
                    qml.RZ(phi=angle, wires=[qubit])
        
        # Local Entanglement: Create a ring of CNOT gates connecting adjacent qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Global Entanglement: Butterfly-pattern entanglement using CZ gates
        # Determine the number of stages in the butterfly network
        stages = math.ceil(math.log2(self.n_qubits))
        for s in range(stages):
            step = 1 << s  # equivalent to 2**s
            for i in range(self.n_qubits):
                partner = i ^ step  # bitwise XOR to determine the pairing
                # Ensure valid partner and avoid duplicate pairs
                if partner < self.n_qubits and i < partner:
                    qml.CZ(wires=[i, partner])
