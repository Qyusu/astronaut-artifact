import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicFeatureMapOptimizedPermutationGlobalEntangleV7(BaseFeatureMap):
    """Cyclic Feature Map with Optimized Permutation and Global Entanglement V7.

    This feature map encodes an 80-dimensional input vector into a quantum circuit. The circuit is designed
    to be executed on a 10-qubit simulator (though it can adapt to any number of qubits) and proceeds as follows:

      1. Apply Hadamard gates on all qubits to prepare a uniform superposition.
      2. Cycle 1 Encoding: Distribute the 80 features in a round-robin fashion such that for each feature i
         (with i in 0-indexed notation corresponding to i+1 in 1-indexing):
           - If (i+1) is odd, perform an RX rotation with angle π·x[i].
           - If (i+1) is even, perform an RZ rotation with angle π·x[i].
      3. Ring Entanglement: Apply CNOT gates between each qubit and its neighbor (using wrap-around).
      4. Optimized Cyclic Permutation: Execute a right cyclic shift via SWAP gates. This is implemented by
         applying a sequence of SWAP operations from the last qubit down to the first qubit. Note that while
         this implementation is sequential, on actual hardware such SWAPs may be parallelized to reduce circuit depth.
      5. Cycle 2 Encoding: Re-encode the 80 features using the same round-robin scheme but swapped rotation axes:
           - If (i+1) is odd, perform an RZ rotation with angle π·x[i].
           - If (i+1) is even, perform an RX rotation with angle π·x[i].
      6. Cross Entanglement: Apply CZ gates connecting each qubit with the qubit 4 positions ahead (modulo the number of qubits).
      7. Global Entanglement: Implement a star entanglement configuration by applying CNOT gates from qubit 0 to all other qubits.

    The full circuit is given by:
      U(x) = U_global · U_cross · U_cycle2(x) · U_perm · U_ring · U_cycle1(x) · (H^⊗n)

    The corresponding quantum kernel is:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Cyclic Feature Map with Optimized Permutation and Global Entanglement V7.

        Args:
            n_qubits (int): Number of qubits. Although this feature map is designed with a 10-qubit simulator in mind,
                            it can be applied to different qubit counts with a round-robin encoding of 80 features.
            scale (float, optional): Scaling factor for rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Feature Map with Optimized Permutation and Global Entanglement V7.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values in [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Step 1: Apply Hadamard gates to all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Cycle 1 Encoding
        # Distribute the features in a round-robin manner. For each feature i (0-indexed):
        #   - If (i+1) is odd, use RX rotation; if (i+1) is even, use RZ rotation.
        for i in range(80):
            target = i % self.n_qubits
            angle = self.scale * x[i]
            if ((i + 1) % 2) == 1:
                qml.RX(phi=angle, wires=[target])
            else:
                qml.RZ(phi=angle, wires=[target])

        # Step 3: Ring Entanglement
        # Apply CNOT gates between each qubit and its neighbor (with wrap-around)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 4: Optimized Cyclic Permutation
        # Perform a right cyclic shift via a series of SWAP gates.
        # Here we use sequential SWAPs from the last qubit down to the first qubit.
        for i in reversed(range(1, self.n_qubits)):
            qml.SWAP(wires=[i, i - 1])

        # Step 5: Cycle 2 Encoding
        # Re-encode the features with swapped rotation axes:
        #   - If (i+1) is odd, use RZ rotation; if (i+1) is even, use RX rotation.
        for i in range(80):
            target = i % self.n_qubits
            angle = self.scale * x[i]
            if ((i + 1) % 2) == 1:
                qml.RZ(phi=angle, wires=[target])
            else:
                qml.RX(phi=angle, wires=[target])

        # Step 6: Cross Entanglement
        # Apply CZ gates connecting each qubit with the qubit 4 positions ahead (modulo the total number of qubits)
        for q in range(self.n_qubits):
            target = (q + 4) % self.n_qubits
            qml.CZ(wires=[q, target])

        # Step 7: Global Entanglement
        # Implement a star configuration by connecting qubit 0 to all other qubits via CNOT gates
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
