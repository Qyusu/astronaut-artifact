import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicFeatureMapWithLayeredDataReassignmentAndCompleteGlobalEntanglementV8OptimizedEnhanced(BaseFeatureMap):
    """Cyclic Feature Map with Layered Data-Reassignment and Complete Global Entanglement V8 (Optimized Enhanced)

    This feature map encodes an 80-dimensional input vector into a quantum circuit designed to run on a 10-qubit
    simulator. The circuit is constructed as follows:

      1. Initialization: Apply Hadamard gates on all 10 qubits to create a uniform superposition.

      2. Cycle 1 Encoding (U_cycle1):
         Each of the 80 input features is assigned in a round-robin manner to a qubit (using i mod 10).
         For feature i (1-indexed), if i is even, the feature is encoded using an RZ rotation; if i is odd, using an RX rotation,
         with rotation angle theta = π * x_i.

      3. Local Ring Entanglement (U_ring):
         Apply a ring of CNOT gates connecting each qubit to its neighbor (with wrap-around).

      4. First Permutation Layer (U_perm1):
         A cyclic right shift by one is implemented via a sequence of SWAP gates. Although here implemented sequentially,
         these SWAPs can be optimized to run in parallel on hardware that supports it.

      5. Cycle 2 Encoding (U_cycle2):
         The encoding is repeated on the same 80 features but with reversed rotation axes: for feature i (1-indexed), if i is even,
         an RX rotation is applied; if odd, an RZ rotation is used.

      6. Second Permutation Layer (U_perm2):
         A second cyclic right shift by one is applied (again via SWAP gates) to further mix the data assignment.

      7. Global Entanglement (U_global):
         Finally, CZ gates are applied between every pair of qubits, ensuring complete inter-qubit entanglement.

    The full circuit is given by:
      U(x) = U_global · U_perm2 · U_cycle2(x) · U_perm1 · U_ring · U_cycle1(x) · (H^⊗10)

    Quantum kernel can be defined in applications as:
      K(x, x') = |⟨0| U†(x) U(x') |0⟩|²

    Note: The SWAP-based permutation layers are implemented here sequentially for clarity, but in an optimized
          hardware implementation they could be executed in parallel groups to reduce circuit depth.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the cyclic feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            scale (float, optional): Scaling factor for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Feature Map with Layered Data-Reassignment and Complete Global Entanglement V8 (Optimized Enhanced).

        The circuit carries out the following steps:
          1. Prepare all qubits in superposition using Hadamard gates.
          2. Encode features in Cycle 1 using round-robin assignment with RX (for odd-indexed features) and RZ (for even-indexed features).
          3. Apply a ring of CNOT gates for local entanglement.
          4. Apply a cyclic permutation (U_perm1) via SWAP operations to reassign feature data.
          5. Encode features in Cycle 2 with reversed rotation axes (RZ for odd-indexed, RX for even-indexed features).
          6. Apply a second cyclic permutation (U_perm2) via SWAP operations.
          7. Finish with a complete global entanglement layer using CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,) with values in [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Step 1: Apply Hadamard gates to all qubits to create a uniform superposition
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Cycle 1 Encoding: Encode each feature in a round-robin manner
        # For feature i (0-indexed corresponds to 1-indexed feature i+1):
        #   if (i+1) is even -> use RZ, if odd -> use RX, with angle = π * x[i]
        for i in range(80):
            target_qubit = i % self.n_qubits
            angle = self.scale * x[i]
            if ((i + 1) % 2) == 0:
                qml.RZ(phi=angle, wires=[target_qubit])
            else:
                qml.RX(phi=angle, wires=[target_qubit])

        # Step 3: Local Ring Entanglement: Apply CNOT gates in a ring
        for q in range(self.n_qubits):
            qml.CNOT(wires=[q, (q + 1) % self.n_qubits])

        # Step 4: First Permutation Layer (U_perm1): Cyclic right shift by one using SWAP gates
        # Implemented sequentially; note that on hardware these might be executed in parallel if possible.
        for i in reversed(range(1, self.n_qubits)):
            qml.SWAP(wires=[i - 1, i])

        # Step 5: Cycle 2 Encoding: Re-encode features with reversed rotation axes
        # For feature i (0-indexed corresponds to 1-indexed feature i+1):
        #   if (i+1) is even -> use RX, if odd -> use RZ, with angle = π * x[i]
        for i in range(80):
            target_qubit = i % self.n_qubits
            angle = self.scale * x[i]
            if ((i + 1) % 2) == 0:
                qml.RX(phi=angle, wires=[target_qubit])
            else:
                qml.RZ(phi=angle, wires=[target_qubit])

        # Step 6: Second Permutation Layer (U_perm2): Apply another cyclic right shift by one using SWAP gates
        for i in reversed(range(1, self.n_qubits)):
            qml.SWAP(wires=[i - 1, i])

        # Step 7: Global Entanglement: Apply CZ gates between every pair of qubits
        for q in range(self.n_qubits):
            for p in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, p])
