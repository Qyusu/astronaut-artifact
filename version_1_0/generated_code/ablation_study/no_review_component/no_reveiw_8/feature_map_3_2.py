import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Interleaved Multi-Cycle Cyclic Feature Map V3
# This feature map begins by placing all qubits into a uniform superposition using Hadamard gates.
# In Cycle 1, the 80 features are cyclically distributed among the qubits (using the mod operation).
# For each feature i (1-indexed): if i is even, the feature is encoded via an RZ rotation; if i is odd, via an RX rotation.
# Each rotation angle is given by theta = pi * x_i. 
# After Cycle 1, a ring entanglement layer is applied using CNOT gates between each qubit and its neighbor, 
# followed by a controlled-Z (CZ) layer connecting qubits with an offset of 2.
# In Cycle 2, the rotation axes are swapped (even-indexed features use RX and odd-indexed ones use RZ), 
# and finally a star entanglement layer is applied where the central qubit (qubit 0) is entangled with all others via CNOT gates.


class InterleavedMultiCycleCyclicFeatureMapV3(BaseFeatureMap):
    """Interleaved Multi-Cycle Cyclic Feature Map V3.
    
    The circuit applies the following steps:
      1. Initialization: Hadamard gates on all qubits to create a uniform superposition.
      2. Cycle 1 Encoding: For i = 1,...,80, assign feature i to qubit (i mod Q) and apply rotations:
         - Even-indexed features (i mod 2 == 0) are encoded with RZ.
         - Odd-indexed features (i mod 2 == 1) are encoded with RX.
      3. Ring Entanglement: Apply CNOT gates between each qubit and its immediate neighbor (in a ring).
      4. Controlled-Z Layer: Apply CZ gates between each qubit and the qubit offset by 2.
      5. Cycle 2 Encoding: For i = 1,...,80, re-encode features on qubit (i mod Q) with swapped axes:
         - Even-indexed features now use RX.
         - Odd-indexed features now use RZ.
      6. Star Entanglement: Apply CNOT gates from the central qubit (qubit 0) to all other qubits.
    
    All rotation angles use the mapping theta = pi * x_i.
    Note: The input data x must be an 80-dimensional vector, and features are distributed cyclically
          across the available qubits.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Interleaved Multi-Cycle Cyclic Feature Map V3.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit.
            scale (float, optional): Scaling factor for the rotation angles. Default is pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Interleaved Multi-Cycle Cyclic Feature Map V3.
        
        The circuit performs the following operations:
          1. Applies Hadamard gates to all qubits to initialize a uniform superposition.
          2. Encodes the input features (80 dimensions) in Cycle 1 using RX or RZ rotations based on feature index:
             - Even-indexed features (1-indexed) use RZ.
             - Odd-indexed features use RX.
          3. Applies a ring entanglement layer via CNOT gates between adjacent qubits.
          4. Applies a controlled-Z (CZ) layer connecting each qubit with the qubit offset by 2.
          5. Encodes the input features in Cycle 2 with swapped rotation axes:
             - Even-indexed features now use RX.
             - Odd-indexed features now use RZ.
          6. Finally, applies a star entanglement layer where the central qubit (0) is entangled with all other qubits via CNOT gates.
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data x must be of dimension 80.")

        # Step 1: Initialization - Apply Hadamard gate to all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Cycle 1 Encoding - Distribute 80 features cyclically across qubits
        for i in range(80):
            qubit = i % self.n_qubits
            angle = self.scale * x[i]
            # Treat features as 1-indexed: if (i+1) is even, use RZ; if odd, use RX
            if ((i + 1) % 2) == 0:
                qml.RZ(phi=angle, wires=[qubit])
            else:
                qml.RX(phi=angle, wires=[qubit])

        # Step 3: Ring Entanglement - Connect each qubit to its immediate neighbor
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 4: Controlled-Z Layer - Entangle each qubit with the qubit at an offset of 2
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CZ(wires=[q, target])

        # Step 5: Cycle 2 Encoding - Re-encode features with swapped rotation axes
        for i in range(80):
            qubit = i % self.n_qubits
            angle = self.scale * x[i]
            if ((i + 1) % 2) == 0:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RZ(phi=angle, wires=[qubit])

        # Step 6: Star Entanglement - Entangle central qubit (0) with all other qubits
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
