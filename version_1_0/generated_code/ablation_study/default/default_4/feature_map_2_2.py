import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualPhasePermutedFeatureMap(BaseFeatureMap):
    """Dual-Phase Permuted Feature Map class.

    This feature map implements a dual-phase encoding strategy on an 80-dimensional PCA input using a 10-qubit circuit.
    The design proceeds as follows:

      Phase 1 (Local Encoding and Entanglement):
        - The 80-dimensional input is partitioned into 10 groups of 8 features each.
        - For each qubit, an alternating sequence of RX and RZ rotations is applied using the corresponding 8 features.
          Specifically, for each qubit i, for j = 0,...,7:
              If j is even: apply RX with angle = π * x, 
              If j is odd:  apply RZ with angle = π * x.
        - A global entanglement layer U_ent1^(1) is then applied by fully entangling all qubits via CZ gates.

      Phase 2 (Reuploading and Entanglement):
        - The same 80-dimensional input is reuploaded in a different manner. For each qubit, the corresponding block of 8 features
          is aggregated (here, using the mean) and a single RY rotation is applied with angle = π * (mean of block).
        - A second global entanglement layer U_ent1^(2) is applied (again fully connecting the qubits via CZ gates).

      Permutation and Final Entanglement:
        - A fixed SWAP permutation (a cyclic left shift by a predetermined number of positions) is then performed across the qubits.
        - Finally, a global entanglement layer U_ent2 is applied to synergize the correlations captured in both phases.

    The overall circuit is given by:
      |Φ(x)⟩ = U_ent2 · U_swap · [ (U_ent1^(2) · ∏_{i=1}^{10} U_encode^(2)_i(x)) · (U_ent1^(1) · ∏_{i=1}^{10} U_encode^(1)_i(x)) ] |0⟩^(⊗10)

    Default parameters:
      - n_qubits = 10
      - swap_shift = 3 (cyclic left shift by 3 positions)
    """

    def __init__(self, n_qubits: int = 10, swap_shift: int = 3) -> None:
        """Initialize the Dual-Phase Permuted Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10 (implying an 80-dimensional input, with each qubit receiving 8 features).
            swap_shift (int): Number of positions for the cyclic permutation via SWAP gates. Default is 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.swap_shift = swap_shift
        # For an 80-dimensional input, we expect 8 features per qubit
        self.features_per_qubit = 8

    def _fully_connected_entanglement(self) -> None:
        """Apply a fully connected entanglement layer using CZ gates between every unique pair of qubits."""
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def _cyclic_swap(self) -> None:
        """Apply a cyclic permutation using SWAP gates that implements a circular left shift by 'swap_shift' positions."""
        # A cyclic left shift by 1 can be achieved by sequentially swapping neighboring qubits
        # Repeating this process 'swap_shift' times yields a left shift by that many positions.
        for _ in range(self.swap_shift):
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dual-Phase Permuted Feature Map.
        
        The input x is expected to be a normalized 80-dimensional vector. The circuit proceeds in two phases:
          Phase 1: Each qubit is encoded with an alternating sequence of RX and RZ rotations using its assigned 8 features,
                   followed by a fully connected entanglement layer.
          Phase 2: Each qubit is reuploading the input via a single RY rotation (using the mean of its 8 features),
                   followed by a second fully connected entanglement layer.
        Then, a fixed SWAP permutation is applied, and a final global entanglement layer is enacted.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        expected_features = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Phase 1: Local encoding using alternating RX and RZ rotations
        for qubit in range(self.n_qubits):
            start = qubit * self.features_per_qubit
            block = x[start:start + self.features_per_qubit]
            # Apply 8 rotations: even indices -> RX, odd indices -> RZ, angle = π * feature_value
            for j in range(self.features_per_qubit):
                angle = np.pi * block[j]
                if j % 2 == 0:
                    qml.RX(phi=angle, wires=qubit)
                else:
                    qml.RZ(phi=angle, wires=qubit)
        
        # Apply the first entanglement U_ent1^(1)
        self._fully_connected_entanglement()
        
        # Phase 2: Reuploading with RY rotations
        for qubit in range(self.n_qubits):
            start = qubit * self.features_per_qubit
            block = x[start:start + self.features_per_qubit]
            # Aggregate the block into a single parameter (using the mean here) and apply RY rotation
            angle = np.pi * np.mean(block)
            qml.RY(phi=angle, wires=qubit)
        
        # Apply the second entanglement U_ent1^(2)
        self._fully_connected_entanglement()
        
        # Apply the fixed SWAP permutation
        self._cyclic_swap()
        
        # Apply the final global entanglement U_ent2
        self._fully_connected_entanglement()
