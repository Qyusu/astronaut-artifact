import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class EnhancedModularDenseRotationWithTreeEntanglementFeatureMap(BaseFeatureMap):
    """Enhanced Modular Dense Rotation with Tree Entanglement feature map.

    This feature map encodes an 80-dimensional PCA-reduced input vector by splitting it evenly into 10 groups (one per qubit),
    with each group containing 8 features. For each qubit, a fixed rotation sequence is applied in the following order:
        R_Y, R_X, R_Z, R_X, R_Y, R_X, R_Z, R_X.
    Each rotation angle is determined by multiplying the corresponding feature by a fixed scaling factor (alpha),
    which is derived from the PCA variance analysis.

    After the local rotations are applied to all qubits, a tree-like entanglement operator (U_tree) is implemented
    via a hierarchical arrangement of CNOT gates. This entanglement structure first couples adjacent qubits and then
    progressively connects groups of qubits in a binary-tree fashion to capture both local and global correlations.

    The complete unitary transformation is given by:
        |Φ(x)⟩ = U_tree (⊗_{j=1}^{10} [ R_Y(α·x_{8(j-1)+1}), R_X(α·x_{8(j-1)+2}), R_Z(α·x_{8(j-1)+3}),
                                       R_X(α·x_{8(j-1)+4}), R_Y(α·x_{8(j-1)+5}), R_X(α·x_{8(j-1)+6}),
                                       R_Z(α·x_{8(j-1)+7}), R_X(α·x_{8(j-1)+8}) ] ) |0⟩^(⊗10).

    Attributes:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        alpha (float): Fixed scaling factor applied to each feature to determine the rotation angles (default is 1.0).
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0) -> None:
        """Initialize the Enhanced Modular Dense Rotation with Tree Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha (float): Scaling factor for rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.features_per_qubit: int = 8  # Each qubit encodes 8 features from the 80-dimensional input

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Modular Dense Rotation with Tree Entanglement feature map.

        The circuit is constructed in two main stages:
          1. Local encoding: For each qubit, an 8-gate rotation sequence is applied. The sequence is:
             R_Y, R_X, R_Z, R_X, R_Y, R_X, R_Z, R_X, where the rotation angles are computed as alpha times
             the corresponding feature from an 80-dimensional input (divided evenly among the qubits).
          2. Tree entanglement (U_tree): A tree-like entanglement structure is applied by recursively pairing qubits
             and entangling them via CNOT gates in a hierarchical, binary-tree fashion.

        Args:
            x (np.ndarray): Input data sample; expected shape is (n_qubits * 8,), typically (80,).
        """
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input sample must be of length {expected_length}, but got {x.shape[0]}")

        # Stage 1: Local dense rotations for each qubit
        for qubit in range(self.n_qubits):
            base = qubit * self.features_per_qubit
            # Apply the fixed rotation sequence:
            # Order: R_Y, R_X, R_Z, R_X, R_Y, R_X, R_Z, R_X
            qml.RY(phi=self.alpha * x[base + 0], wires=[qubit])
            qml.RX(phi=self.alpha * x[base + 1], wires=[qubit])
            qml.RZ(phi=self.alpha * x[base + 2], wires=[qubit])
            qml.RX(phi=self.alpha * x[base + 3], wires=[qubit])
            qml.RY(phi=self.alpha * x[base + 4], wires=[qubit])
            qml.RX(phi=self.alpha * x[base + 5], wires=[qubit])
            qml.RZ(phi=self.alpha * x[base + 6], wires=[qubit])
            qml.RX(phi=self.alpha * x[base + 7], wires=[qubit])

        # Stage 2: Apply the tree-like entanglement operator
        self.apply_tree_entanglement(list(range(self.n_qubits)))

    def apply_tree_entanglement(self, qubits: list) -> None:
        """Apply a tree-like entanglement structure using a hierarchical arrangement of CNOT gates.

        The strategy is to recursively pair qubits and entangle them using CNOT gates until a single node remains.
        This creates a binary-tree structure that efficiently links all qubits.

        Args:
            qubits (list[int]): List of qubit indices to entangle.
        """
        nodes = qubits.copy()
        while len(nodes) > 1:
            new_nodes = []
            # Pair up adjacent nodes
            for i in range(0, len(nodes) - 1, 2):
                control = nodes[i]
                target = nodes[i + 1]
                qml.CNOT(wires=[control, target])
                new_nodes.append(control)
            # If there is an odd qubit out, carry it to the next level
            if len(nodes) % 2 == 1:
                new_nodes.append(nodes[-1])
            nodes = new_nodes
