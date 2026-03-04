import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedOverlapDualEntanglementMap(BaseFeatureMap):
    """
    Refined Overlap Dual Entanglement Map feature map.

    This feature map distributes an 80-dimensional input (PCA reduced) among qubits using an overlapping
    assignment. Each qubit is assigned 16 features according to the mapping:
      h(j, k) = (j*8 + k) mod 80,
    where j is the qubit index (0-indexed) and k = 0,...,15. This results in an overlap of 8 features between
    neighboring qubits. For each feature assigned to a qubit, the encoding applies an RY rotation with an angle
    of π * x followed by an RZ rotation with an angle of (π/2) * x, providing a strict linear, non-trainable
    transformation of the data.

    After the local encoding of each qubit, two entanglement layers are applied:
      1. A local entanglement layer which applies controlled-Z (CZ) gates between adjacent qubits to capture fine-grained
         correlations.
      2. A global entanglement layer which applies controlled-phase gates arranged in a ring topology (i.e.,
         qubit j entangled with qubit (j+1) mod n_qubits) using a fixed phase rotation to aggregate broader
         inter-qubit correlations.

    Hyperparameters:
      global_phase (float): Phase used in the controlled-phase gate for the global entanglement layer, default is π/4.
    """

    def __init__(self, n_qubits: int, global_phase: float = np.pi / 4) -> None:
        """Initialize the Refined Overlap Dual Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the target simulator).
            global_phase (float, optional): Phase angle for the global entanglement layer. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.global_phase: float = global_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Refined Overlap Dual Entanglement Map.

        The circuit performs the following steps:
          1. For each qubit j, assign 16 features in an overlapping manner using the mapping:
               feature_index = (j*8 + k) mod 80,  k = 0,1,...,15
             and encode each feature with an RY rotation (angle = π * x) followed by an RZ rotation (angle = (π/2) * x).

          2. Apply a local entanglement layer using controlled-Z (CZ) gates between adjacent qubits (from qubit 0 to n_qubits-2).

          3. Apply a global entanglement layer by applying controlled-phase gates (ControlledPhaseShift) in a ring topology
             (each qubit entangled with the next, with the last qubit entangled with the first) using a fixed phase rotation.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        
        # Step 1: Local encoding for each qubit with overlapping feature assignment
        for qubit in range(self.n_qubits):
            for k in range(16):
                # Compute the feature index using the overlapping assignment rule
                feature_index = (qubit * 8 + k) % 80
                feature_value: float = x[feature_index]
                
                # Apply RY rotation with angle π * x[feature_index]
                qml.RY(phi=np.pi * feature_value, wires=[qubit])
                
                # Apply RZ rotation with angle (π/2) * x[feature_index]
                qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
        
        # Step 2: Local entanglement layer using controlled-Z between adjacent qubits
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        
        # Step 3: Global entanglement layer in a ring topology using controlled-phase gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.global_phase, wires=[qubit, next_qubit])
