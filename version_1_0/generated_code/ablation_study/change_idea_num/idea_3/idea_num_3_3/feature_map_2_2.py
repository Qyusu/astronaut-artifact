import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class GlobalInterferometricTripleRotationKernelWithTreeEntanglementFeatureMap(BaseFeatureMap):
    """Global Interferometric Triple-Rotation Kernel with Tree Entanglement feature map.

    This feature map encodes an 80-dimensional input vector into a quantum state using fixed, non-trainable linear maps.
    For each qubit i, three sequential rotations are applied:
      - R_Y with angle computed as the dot product of a fixed weight vector (alpha_i) with the input
      - R_X with angle computed as the dot product of a fixed weight vector (gamma_i) with the input
      - R_Z with angle computed as the dot product of a fixed weight vector (beta_i) with the input
    When applied in sequence (R_Y, then R_X, then R_Z), the overall operation on qubit i becomes
    R_Z(β_i · x) R_X(γ_i · x) R_Y(α_i · x).

    After the local triple rotations, a tree-structured entanglement layer (U_tree) is applied.
    U_tree is implemented via a hierarchical arrangement of CNOT gates that recursively pair qubits to
    propagate correlations across the circuit. Optionally, adaptive noise mitigation strategies (e.g.,
    Bit Flip Tolerance) can be integrated into this layer.

    Formula:
      |Φ(x)⟩ = U_tree [⊗_{i=1}^{10} (R_Z(β_i · x) R_X(γ_i · x) R_Y(α_i · x))] |0⟩^(⊗10).

    Attributes:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        alpha (np.ndarray): Fixed matrix of shape (n_qubits, 80) for computing R_Y rotation angles.
        beta  (np.ndarray): Fixed matrix of shape (n_qubits, 80) for computing R_Z rotation angles.
        gamma (np.ndarray): Fixed matrix of shape (n_qubits, 80) for computing R_X rotation angles.
    """

    def __init__(self, n_qubits: int = 10,
                 alpha: np.ndarray = None,
                 beta: np.ndarray = None,
                 gamma: np.ndarray = None) -> None:
        """Initialize the Global Interferometric Triple-Rotation Kernel with Tree Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            alpha (np.ndarray): Fixed matrix of shape (n_qubits, 80) for computing R_Y rotation angles.
                                If None, a default matrix is created with each row linearly spaced from i to i+1.
            beta (np.ndarray): Fixed matrix of shape (n_qubits, 80) for computing R_Z rotation angles.
                               If None, a default matrix is created with each row linearly spaced from i+1 to i+2.
            gamma (np.ndarray): Fixed matrix of shape (n_qubits, 80) for computing R_X rotation angles.
                                If None, a default matrix is created with each row linearly spaced from i+2 to i+3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Initialize fixed weight matrices if not provided
        if alpha is None:
            self.alpha = np.array([np.linspace(i, i + 1, 80) for i in range(self.n_qubits)])
        else:
            self.alpha = alpha
        
        if beta is None:
            self.beta = np.array([np.linspace(i + 1, i + 2, 80) for i in range(self.n_qubits)])
        else:
            self.beta = beta
        
        if gamma is None:
            self.gamma = np.array([np.linspace(i + 2, i + 3, 80) for i in range(self.n_qubits)])
        else:
            self.gamma = gamma
        
        # Validate the shape of the matrices
        expected_shape = (self.n_qubits, 80)
        if self.alpha.shape != expected_shape:
            raise ValueError(f"alpha must have shape {expected_shape}, but got {self.alpha.shape}")
        if self.beta.shape != expected_shape:
            raise ValueError(f"beta must have shape {expected_shape}, but got {self.beta.shape}")
        if self.gamma.shape != expected_shape:
            raise ValueError(f"gamma must have shape {expected_shape}, but got {self.gamma.shape}")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Global Interferometric Triple-Rotation Kernel with Tree Entanglement.
        
        The circuit performs the following steps:
          1. For each qubit i, three angles are computed as:
               angle_y = (alpha_i · x),
               angle_x = (gamma_i · x),
               angle_z = (beta_i · x).
             The rotations are then applied in the order: R_Y, then R_X, then R_Z, yielding the operation
             R_Z(β_i · x) R_X(γ_i · x) R_Y(α_i · x) on qubit i.
          2. A tree-structured entanglement layer (U_tree) is applied via a hierarchical arrangement of CNOT gates,
             which recursively pairs qubits to aggregate local encodings into a global representation.
             (Adaptive noise mitigation strategies can be incorporated here if needed.)
        
        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        # Validate input shape
        if x.shape[0] != 80:
            raise ValueError(f"Input sample must be of length 80, but got {x.shape[0]}")
        
        # Local encoding: Apply triple rotations on each qubit
        for i in range(self.n_qubits):
            # Compute angles using fixed weight vectors
            angle_y: float = float(np.dot(self.alpha[i], x))
            angle_x: float = float(np.dot(self.gamma[i], x))
            angle_z: float = float(np.dot(self.beta[i], x))
            
            # Apply rotations in sequence: first R_Y, then R_X, and finally R_Z
            qml.RY(phi=angle_y, wires=[i])
            qml.RX(phi=angle_x, wires=[i])
            qml.RZ(phi=angle_z, wires=[i])
        
        # Global entanglement: Apply a tree-structured entanglement layer
        self.apply_tree_entanglement(list(range(self.n_qubits)))

    def apply_tree_entanglement(self, qubits: list) -> None:
        """Apply a tree-structured entanglement layer using a hierarchical arrangement of CNOT gates.
        
        This method recursively pairs qubits and entangles them using CNOT gates to form a binary-tree structure,
        effectively propagating correlations across the circuit.
        
        Args:
            qubits (list[int]): List of qubit indices to entangle.
        """
        nodes = qubits.copy()
        while len(nodes) > 1:
            new_nodes = []
            # Pair up adjacent nodes and entangle them
            for i in range(0, len(nodes) - 1, 2):
                control = nodes[i]
                target = nodes[i + 1]
                qml.CNOT(wires=[control, target])
                new_nodes.append(control)
            # If there's an unpaired qubit, carry it forward
            if len(nodes) % 2 == 1:
                new_nodes.append(nodes[-1])
            nodes = new_nodes
