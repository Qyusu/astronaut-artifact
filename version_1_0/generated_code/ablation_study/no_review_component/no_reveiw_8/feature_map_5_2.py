import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDualCycleCyclicFeatureMapV5(BaseFeatureMap):
    """Optimized Dual-Cycle Cyclic Feature Map V5.

    This feature map is designed to encode an 80-dimensional input vector (PCA-reduced and normalized
    to [0,1]) into a quantum circuit on a 10-qubit device. The circuit follows these steps:

      1. Initialization: Apply Hadamard gates on all qubits to create a uniform superposition.

      2. Cycle 1 Encoding: The 80 features are cyclically assigned to qubits.
         For each feature (indexed i from 1 to 80):
           - If the feature is even-indexed (i mod 2 == 0), apply an Rz rotation with angle π * x_i.
           - If the feature is odd-indexed (i mod 2 == 1), apply an Rx rotation with angle π * x_i.
         (Note: In the code, features are zero-indexed so the condition is applied on (i+1)).

      3. Ring Entanglement: Apply CNOT gates in a ring topology, connecting each qubit q to qubit (q+1) mod n_qubits.

      4. Cycle 2 Encoding: Repeat the encoding of the 80 features with the bases swapped:
           - If the feature is even-indexed, apply an Rx rotation.
           - If the feature is odd-indexed, apply an Rz rotation.

      5. Cross Entanglement: Apply CZ gates connecting each qubit q to qubit (q+5) mod n_qubits to enhance global interactions.

    The full unitary is represented as:
      U(x) = U_cross · U_cycle2(x) · U_ring · U_cycle1(x) · H^(⊗n_qubits)

    where the rotation angles are given by θ = π * x.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Optimized Dual-Cycle Cyclic Feature Map V5.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the intended simulator).
            scale (float, optional): Scaling factor for the rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Dual-Cycle Cyclic Feature Map V5.

        The circuit steps are:
          1. Apply Hadamard gates to all qubits.
          2. Cycle 1 Encoding: For each feature i (0-indexed from 0 to 79), cyclically assign the feature
             to qubit (i mod n_qubits) and apply:
               - Rx (if (i+1) is odd) or Rz (if (i+1) is even) with angle = π * x[i].
          3. Ring Entanglement: Apply CNOT gates between each qubit and its immediate neighbor.
          4. Cycle 2 Encoding: For each feature i, re-encode on qubit (i mod n_qubits) with swapped rotations:
               - Rz (if (i+1) is odd) or Rx (if (i+1) is even) with angle = π * x[i].
          5. Cross Entanglement: Apply CZ gates connecting each qubit q with qubit ((q+5) mod n_qubits).

        Args:
            x (np.ndarray): Input data vector of shape (80,), with each element pre-normalized to [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Step 1: Initialization with Hadamard gates
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Cycle 1 Encoding
        # For i from 0 to 79, assign feature i to qubit (i mod n_qubits)
        for i in range(80):
            wire = i % self.n_qubits
            angle = self.scale * x[i]
            # Using one-indexed condition: if (i+1) is even, use Rz; if odd, use Rx
            if ((i + 1) % 2) == 0:
                qml.RZ(phi=angle, wires=[wire])
            else:
                qml.RX(phi=angle, wires=[wire])

        # Step 3: Ring Entanglement with CNOT gates between neighboring qubits
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 4: Cycle 2 Encoding with swapped rotation bases
        for i in range(80):
            wire = i % self.n_qubits
            angle = self.scale * x[i]
            # Now swap: if (i+1) is even, use Rx; if odd, use Rz
            if ((i + 1) % 2) == 0:
                qml.RX(phi=angle, wires=[wire])
            else:
                qml.RZ(phi=angle, wires=[wire])

        # Step 5: Cross Entanglement using CZ gates connecting qubit q to (q+5) mod n_qubits
        for q in range(self.n_qubits):
            target = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, target])
