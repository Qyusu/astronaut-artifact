import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Cyclic Global Ring Entangled Feature Map.

    In this design, each of the 80 PCA-reduced features is assigned to a qubit using a modulo operation in a round-robin fashion.
    For feature i (i = 1,...,80), the feature is encoded by applying a rotation gate with an angle of θ = π * x_i.
    The rotation axis is chosen cyclically based on (i mod 3):
        if (i mod 3 == 0): use RZ
        if (i mod 3 == 1): use RX
        if (i mod 3 == 2): use RY
    After the feature encoding, a global entanglement layer is applied using a ring of CNOT gates that connects
    each qubit to its nearest neighbor in a closed loop. Specifically, for each qubit q (using 0-indexing), a CNOT
    is applied with control q and target (q+1) mod Q, where Q is the total number of qubits. This constructs a
    closed ring, ensuring that local encodings are interconnected to capture higher-order correlations.

    Note: The implementation assumes that the quantum circuit will be executed on a 10-qubit simulator, but the
    encoding itself is defined independently of the number of qubits.
    """
    
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Cyclic Global Ring Entangled Feature Map.

        Args:
            n_qubits (int): Number of qubits available in the quantum circuit. For a 10-qubit simulator, n_qubits should be 10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Global Ring Entangled Feature Map.
        
        This method implements the following steps:
          1. For each feature i (i = 1,...,80):
             - Determine the assigned qubit using: qubit = (i mod Q), with Q being the total number of qubits.
             - Compute the rotation angle as θ = π * x[i-1] (note: x is 0-indexed, so feature i corresponds to x[i-1]).
             - Apply a rotation gate chosen cyclically based on i mod 3:
                   if (i mod 3 == 0): apply RZ
                   if (i mod 3 == 1): apply RX
                   if (i mod 3 == 2): apply RY
          2. After encoding all features, apply a global entanglement layer to create a closed ring of qubits:
             - For each qubit q (0-indexed), apply a CNOT with control q and target (q+1) mod n_qubits.
        
        Args:
            x (np.ndarray): Input data array of shape (80,), with each element normalized in [0.0, 1.0].
        """
        # Encode each feature with the respective single-qubit rotation
        # Note: The features are 1-indexed in the design, so we use (i+1) for the calculation.
        for i in range(80):
            # Feature index for design is i+1
            feature_id = i + 1
            # Assign feature to qubit using modulo operation (0-indexed qubits)
            qubit: int = feature_id % self.n_qubits
            # Compute the rotation angle
            angle: float = np.pi * x[i]
            
            # Choose the rotation axis in a cyclic manner based on feature_id mod 3
            remainder: int = feature_id % 3
            if remainder == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif remainder == 1:
                qml.RX(phi=angle, wires=[qubit])
            elif remainder == 2:
                qml.RY(phi=angle, wires=[qubit])
        
        # Apply the global entanglement layer as a ring of CNOT gates
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # End of feature map circuit
        return
