import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Multi-Layer Feature Reuploading with Composite Entanglement Feature Map.

    This feature map encodes an 80-dimensional input by dividing it into segments assigned to each qubit. For a system of
    n_qubits (typically 10), the 80-dimensional vector is partitioned into n_qubits segments, each containing 8 features.
    For each qubit, three rotation angles are computed using fixed, non-trainable linear functions:
      - The primary angle is the weighted sum (with coefficients a_j) of all 8 features.
      - The first secondary angle is the weighted sum (with coefficients b_j) of the first 4 features.
      - The second secondary angle is the weighted sum (with coefficients c_j) of the last 4 features.
    The qubit then undergoes sequential rotations: an RY rotation with the primary angle, followed by an RZ rotation with
    the first secondary angle, and a final RY rotation with the second secondary angle.
    After the local rotations, the circuit applies a composite entanglement mechanism that consists of a ladder-based
    CNOT entanglement (linking adjacent qubits) and a star-pattern entanglement (connecting a designated central qubit with
    all other qubits). These operations are repeated L times (given by the reps parameter).
    
    Formula:
      |Φ(x)⟩ = ∏_(l=1)^L [ U_star · U_ladder · ⨂_(i=1)^(n_qubits) ( RY(φ_(i,1)^(l)) · RZ(φ_(i,2)^(l)) · RY(φ_(i,3)^(l)) )] |0⟩^⊗n_qubits
    where for qubit i:
      φ_(i,1)^(l) = Σ_(j=1)^8 a_j · x_(8(i-1)+j)
      φ_(i,2)^(l) = Σ_(j=1)^4 b_j · x_(8(i-1)+j)
      φ_(i,3)^(l) = Σ_(j=5)^8 c_j · x_(8(i-1)+j)
    """

    def __init__(self, n_qubits: int, reps: int = 1, 
                 a: np.ndarray = None, b: np.ndarray = None, c: np.ndarray = None) -> None:
        """Initialize the Hierarchical Multi-Layer Feature Reuploading with Composite Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, each qubit is assigned 8 features.
            reps (int, optional): Number of layers to repeat the local rotations and entanglement operations. Defaults to 1.
            a (np.ndarray, optional): Coefficients for the primary rotation (length-8). Defaults to a fixed vector.
            b (np.ndarray, optional): Coefficients for the first secondary rotation (length-4). Defaults to a fixed vector.
            c (np.ndarray, optional): Coefficients for the second secondary rotation (length-4). Defaults to a fixed vector.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps

        # Set default coefficient vectors if not provided
        if a is None:
            # Default coefficients for primary angle (length 8)
            self.a: np.ndarray = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        else:
            if len(a) != 8:
                raise ValueError('Coefficient vector a must be of length 8.')
            self.a: np.ndarray = np.array(a)

        if b is None:
            # Default coefficients for first secondary angle (length 4)
            self.b: np.ndarray = np.array([0.2, 0.2, 0.2, 0.2])
        else:
            if len(b) != 4:
                raise ValueError('Coefficient vector b must be of length 4.')
            self.b: np.ndarray = np.array(b)

        if c is None:
            # Default coefficients for second secondary angle (length 4)
            self.c: np.ndarray = np.array([0.3, 0.3, 0.3, 0.3])
        else:
            if len(c) != 4:
                raise ValueError('Coefficient vector c must be of length 4.')
            self.c: np.ndarray = np.array(c)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the hierarchical multi-layer feature reuploading with composite entanglement.

        The 80-dimensional input x is partitioned into n_qubits segments of 8 features each.
        For each qubit i, three rotation angles are computed as follows:
          φ_(i,1) = sum(a_j * x[8*i + j])   for j = 0,...,7
          φ_(i,2) = sum(b_j * x[8*i + j])   for j = 0,...,3
          φ_(i,3) = sum(c_j * x[8*i + j])   for j = 4,...,7
        The qubit then undergoes the sequential rotations:
          RY(φ_(i,1)) → RZ(φ_(i,2)) → RY(φ_(i,3))
        After the local rotations across all qubits, a composite entanglement operation is applied:
          - Ladder Entanglement: CNOT gates are applied between adjacent qubits (0 to n_qubits-2).
          - Star-Pattern Entanglement: A designated central qubit (n_qubits//2) is connected via CNOT gates to all other qubits.
        The entire sequence (local rotations followed by entanglement) is repeated for the number of layers specified by reps.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        expected_dim: int = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")
        
        block_size: int = 8  # Each qubit gets 8 features

        for l in range(self.reps):
            # Local feature encoding for each qubit
            for i in range(self.n_qubits):
                start_idx: int = i * block_size
                end_idx: int = (i + 1) * block_size
                x_block: np.ndarray = x[start_idx:end_idx]
                
                # Compute the rotation angles using fixed, non-trainable linear functions
                phi_primary: float = np.dot(self.a, x_block)       # Use all 8 features
                phi_secondary1: float = np.dot(self.b, x_block[:4])  # Use first 4 features
                phi_secondary2: float = np.dot(self.c, x_block[4:])   # Use last 4 features
                
                # Apply the sequential local rotations
                qml.RY(phi=phi_primary, wires=[i])
                qml.RZ(phi=phi_secondary1, wires=[i])
                qml.RY(phi=phi_secondary2, wires=[i])
            
            # Ladder-based entanglement: Connect adjacent qubits using CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Star-pattern entanglement: Connect a central qubit with all others
            central_qubit: int = self.n_qubits // 2
            for i in range(self.n_qubits):
                if i != central_qubit:
                    qml.CNOT(wires=[central_qubit, i])
