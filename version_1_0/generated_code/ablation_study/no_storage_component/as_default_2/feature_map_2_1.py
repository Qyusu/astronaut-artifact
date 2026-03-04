import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedLayeredDualAxisFeatureMapWithHybridEntanglement(BaseFeatureMap):
    """Enhanced Layered Dual-Axis Feature Map with Hybrid Entanglement.
    
    This feature map first divides an 80-dimensional normalized input into 10 groups (each with 8 features).
    For every feature within a group assigned to a qubit, a dual-axis rotation is applied sequentially: an
    R_y gate (encoding amplitude information) is applied first, immediately followed by an R_z gate (encoding phase
    information) with the rotation angle computed as 2π times the respective feature value. 
    
    After applying these local rotations on all qubits, a two-stage entanglement layer is executed:
      1. A ring of CNOT gates that connect each qubit to its neighbor, with the last qubit wrapping around to the first.
      2. A set of long-range CNOT gates from a designated hub qubit (chosen as qubit 0) to all other qubits.
    
    The entire procedure is repeated for a specified number of layers (reps) to deepen the state encoding.
    
    The overall circuit is described by:
      \Phi(x) = \prod_{l=1}^{L} \Bigg( \Big[ \bigotimes_{j=1}^{10} \prod_{r=1}^{8} \big( R_y(2\pi\, x_{8(j-1)+r}) 
                  R_z(2\pi\, x_{8(j-1)+r}) \big) \Big] \cdot E_{hybrid} \Bigg)|0\rangle,
    where
      E_{hybrid} = \Big( \prod_{j=1}^{10} CNOT(j, (j+1) mod 10) \Big) \cdot \Big( \prod_{j=2}^{10} CNOT(1, j) \Big),
    with the understanding that the gate indices here are 1-indexed. In this implementation, zero-indexing is used, 
    so the ring entanglement connects qubit i to qubit (i+1) mod n_qubits and the hub entanglement applies CNOTs 
    from qubit 0 to all other qubits.
    
    Note:
      - The input x is expected to be an 80-dimensional numpy array with values in [0,1].
      - By default, n_qubits=10 and input_dim=80, so each qubit encodes 8 features.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, input_dim: int = 80) -> None:
        """Initialize the Enhanced Layered Dual-Axis Feature Map with Hybrid Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            reps (int, optional): Number of repetition layers to apply. Default is 2.
            input_dim (int, optional): Dimensionality of the input data. Default is 80.
                                       It is assumed that input_dim is divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.input_dim: int = input_dim

        # Calculate the group size (number of features per qubit)
        if self.input_dim % self.n_qubits != 0:
            raise ValueError("input_dim must be divisible by n_qubits.")
        self.group_size: int = self.input_dim // self.n_qubits

    def _apply_hybrid_entanglement(self) -> None:
        """Apply the hybrid entanglement layer.
        
        This layer consists of two parts:
          1. A ring of CNOT gates connecting each qubit to its neighbor with periodic boundary conditions.
          2. A set of long-range CNOT gates from a designated hub qubit (qubit 0) to all other qubits.
        """
        # First stage: Ring entanglement
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # Second stage: Long-range entanglement from the hub qubit (qubit 0) to all other qubits
        hub_qubit: int = 0
        for target in range(self.n_qubits):
            if target != hub_qubit:
                qml.CNOT(wires=[hub_qubit, target])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Enhanced Layered Dual-Axis Feature Map with Hybrid Entanglement.
        
        The input data is divided into groups assigned to each qubit. For each feature within a group, the circuit
        applies an R_y rotation (with angle 2π·x) followed by an R_z rotation (with the same angle). After the
        local rotations, a hybrid entanglement layer is applied which first uses a ring of CNOT gates to establish 
        local entanglement and then uses long-range CNOT gates from a designated hub qubit to connect all qubits.
        This entire process is repeated for the number of layers specified in self.reps.
        
        Args:
            x (np.ndarray): Input data as a 1D numpy array of shape (input_dim,). Expected to be normalized in [0,1].
        """
        # Verify that input has the expected dimensionality
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: Expected {self.input_dim}, got {x.shape[0]}")

        # Repeat the layered structure for the specified number of repetitions
        for layer in range(self.reps):
            # Apply dual-axis rotations on each qubit using its corresponding group of features
            for qubit in range(self.n_qubits):
                # For each feature in the group's subset
                for r in range(self.group_size):
                    feature_index = qubit * self.group_size + r
                    angle: float = 2 * np.pi * x[feature_index]
                    # Apply R_y rotation followed by R_z rotation
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Apply the hybrid entanglement layer after the rotations
            self._apply_hybrid_entanglement()
