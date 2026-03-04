import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed.


class HierarchicalPhaseRotationWithInterleavedXBoostAndTreeEntanglementFeatureMap(BaseFeatureMap):
    """Hierarchical Phase-Rotation with Interleaved X-Boost and Tree Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into a quantum state using a layered
    phase-encoding strategy with fixed (non-trainable) linear transformations. For each qubit i, three sequential
    rotations are applied:
      1. An R_Z rotation with an angle computed as the dot product of the fixed weight vector (W1)_i and the input x.
      2. An interleaved R_X rotation with an angle computed as the dot product of the fixed weight vector (W_A)_i and x.
      3. A second R_Z rotation with an angle computed as the dot product of the fixed weight vector (W2)_i and x.

    The overall per-qubit operation is given by:
        R_Z((W2)_i · x) · R_X((W_A)_i · x) · R_Z((W1)_i · x)
    (Note: In our implementation, the R_Z using W1 is applied first, followed by R_X using W_A, and finally the
     R_Z using W2, which is equivalent to the standard right-to-left operator application.)

    After the local rotations, a hierarchical tree entanglement operator U_tree is applied. This operator is
    constructed via a tree-like arrangement of controlled-Z (CZ) gates that recursively pair qubits to merge
    local encodings into a globally coherent quantum state.

    Attributes:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        W1 (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing the first R_Z rotation angles.
        W_A (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing the interleaved R_X rotation angles.
        W2 (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) for computing the second R_Z rotation angles.
    """

    def __init__(self, n_qubits: int = 10, 
                 W1: np.ndarray = None, 
                 W_A: np.ndarray = None, 
                 W2: np.ndarray = None) -> None:
        """Initialize the Hierarchical Phase-Rotation with Interleaved X-Boost and Tree Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            W1 (np.ndarray): Fixed matrix of shape (n_qubits, 80) for the first R_Z rotations.
                If None, a default matrix is created with each row linearly spaced from i to i+1.
            W_A (np.ndarray): Fixed matrix of shape (n_qubits, 80) for the interleaved R_X rotations.
                If None, a default matrix is created with each row linearly spaced from i+1 to i+2.
            W2 (np.ndarray): Fixed matrix of shape (n_qubits, 80) for the second R_Z rotations.
                If None, a default matrix is created with each row linearly spaced from i+2 to i+3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Initialize default weight matrices if they are not provided
        if W1 is None:
            self.W1 = np.array([np.linspace(i, i + 1, 80) for i in range(self.n_qubits)])
        else:
            self.W1 = W1

        if W_A is None:
            self.W_A = np.array([np.linspace(i + 1, i + 2, 80) for i in range(self.n_qubits)])
        else:
            self.W_A = W_A

        if W2 is None:
            self.W2 = np.array([np.linspace(i + 2, i + 3, 80) for i in range(self.n_qubits)])
        else:
            self.W2 = W2

        # Validate shapes of the weight matrices
        expected_shape = (self.n_qubits, 80)
        if self.W1.shape != expected_shape:
            raise ValueError(f"W1 must have shape {expected_shape}, but got {self.W1.shape}")
        if self.W_A.shape != expected_shape:
            raise ValueError(f"W_A must have shape {expected_shape}, but got {self.W_A.shape}")
        if self.W2.shape != expected_shape:
            raise ValueError(f"W2 must have shape {expected_shape}, but got {self.W2.shape}")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hierarchical Phase-Rotation with Interleaved X-Boost and Tree Entanglement feature map.
        
        The circuit executes the following stages:
          1. For each qubit i, compute three angles using fixed linear maps:
             - angle1 = (W1)_i · x, used in the first R_Z rotation.
             - angle2 = (W_A)_i · x, used in the interleaved R_X rotation.
             - angle3 = (W2)_i · x, used in the second R_Z rotation.
             The rotations are applied sequentially: first R_Z(angle1), then R_X(angle2), and finally R_Z(angle3).
          2. A hierarchical tree entanglement layer (U_tree) is applied via a recursive arrangement of controlled-Z gates
             across the qubits.
        
        Args:
            x (np.ndarray): Input data sample, expected shape is (80,).
        """
        # Validate input length
        if x.shape[0] != 80:
            raise ValueError(f"Input sample must be of length 80, but got {x.shape[0]}")
        
        # Local encoding for each qubit
        for i in range(self.n_qubits):
            # Compute rotation angles via dot product with fixed weight vectors
            angle1: float = float(np.dot(self.W1[i], x))
            angle2: float = float(np.dot(self.W_A[i], x))
            angle3: float = float(np.dot(self.W2[i], x))
            
            # Apply the rotations in sequence
            qml.RZ(phi=angle1, wires=[i])
            qml.RX(phi=angle2, wires=[i])
            qml.RZ(phi=angle3, wires=[i])
        
        # Apply the hierarchical tree entanglement operator
        self.apply_tree_entanglement(list(range(self.n_qubits)))

    def apply_tree_entanglement(self, qubits: list) -> None:
        """Apply a tree-structured entanglement layer using controlled-Z gates in a hierarchical arrangement.
        
        This method recursively pairs qubits and applies CZ gates to form a binary tree topology, thereby linking local
        encodings into a coherent global quantum state.
        
        Args:
            qubits (list[int]): List of qubit indices to entangle.
        """
        nodes = qubits.copy()
        while len(nodes) > 1:
            new_nodes = []
            # Pair adjacent nodes and apply controlled-Z gates
            for i in range(0, len(nodes) - 1, 2):
                control = nodes[i]
                target = nodes[i + 1]
                qml.CZ(wires=[control, target])
                new_nodes.append(control)
            # If there's an unpaired qubit, carry it forward
            if len(nodes) % 2 == 1:
                new_nodes.append(nodes[-1])
            nodes = new_nodes
