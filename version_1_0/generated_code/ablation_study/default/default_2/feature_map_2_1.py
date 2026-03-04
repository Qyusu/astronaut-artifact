import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DualLayerInterleavedEncodingWithQubitRemapping(BaseFeatureMap):
    """
    Dual-Layer Interleaved Encoding with Qubit Re-Mapping Feature Map.

    This feature map implements a dual encoding strategy for an 80-dimensional input vector x.
    In the first encoding layer, groups of 8 features are mapped to each of the 10 qubits using a cyclic
    rotation pattern [R_x, R_y, R_x, R_y, ...]. A global entangling layer U_{ge,1} is then applied via a complete
    graph of CZ gates. Next, a fixed qubit re-mapping operator P is implemented by a sequence of SWAP gates,
    effectively permuting the qubits according to a predetermined ordering. The same 80 features are then
    re-uploaded in a second encoding layer using a different cyclic rotation pattern [R_z, R_x, R_z, R_x, ...].
    A final global entangling layer U_{ge,2} using a complete CZ graph completes the mapping.

    Formally:
        |Φ(x)⟩ = U_{ge,2} · U_{rot,2}(x) · P · U_{ge,1} · U_{rot,1}(x) · |0⟩^(⊗10),
    with
        U_{rot,1}(x) = ⨂₍q=1₎¹⁰ ∏₍r=1₎⁸ R_{a₁(r)}(π · f_{q+10·(r-1)}),   a₁(r) cycles as [R_x, R_y, R_x, R_y, ...]
        U_{rot,2}(x) = ⨂₍q=1₎¹⁰ ∏₍r=1₎⁸ R_{a₂(r)}(π · f_{q+10·(r-1)}),   a₂(r) cycles as [R_z, R_x, R_z, R_x, ...]
        U_{ge,i} = ∏₍1 ≤ i < j ≤ 10₎ CZ(i,j),
        P is a fixed permutation implemented via SWAP gates.

    The input x is assumed to be an 80-dimensional numpy array with values normalized to [0, 1].
    """

    def __init__(self, n_qubits: int = 10, permutation: list = None) -> None:
        """
        Initialize the Dual-Layer Interleaved Encoding with Qubit Re-Mapping feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            permutation (list, optional): A list representing the target qubit ordering (a permutation of 0,...,n_qubits-1).
                                          If None, a default reversal permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set default permutation to reverse order if none provided
        if permutation is None:
            self.permutation = list(range(n_qubits))[::-1]
        else:
            if sorted(permutation) != list(range(n_qubits)):
                raise ValueError("Permutation must be a rearrangement of range(n_qubits)")
            self.permutation = permutation

        # Precompute the series of SWAP gates required to implement the fixed permutation operator P.
        # We determine the SWAP operations that re-map the qubits from the initial ordering [0, 1, ..., n_qubits-1]
        # to the target ordering specified in self.permutation.
        swap_gates = []
        current_order = list(range(n_qubits))
        for i in range(n_qubits):
            # Continue swapping until the qubit at position i is the one desired
            while current_order[i] != self.permutation[i]:
                # Find the index j where the desired qubit currently resides
                j = current_order.index(self.permutation[i])
                swap_gates.append((i, j))
                # Apply the swap in our current ordering
                current_order[i], current_order[j] = current_order[j], current_order[i]
        self.swap_gates = swap_gates

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The mapping is performed in the following sequence:
          1. U_{rot,1}(x): For each qubit q, apply 8 rotations with angles π * f, where feature f is selected as
             f_{q + 10*r} (r=0,...,7), using the cyclic pattern [R_x, R_y, R_x, R_y, ...].
          2. U_{ge,1}: Apply a complete graph entanglement using CZ gates on all pairs of qubits.
          3. P: Apply a fixed qubit re-mapping operator, implemented as a sequence of SWAP gates (precomputed in __init__).
          4. U_{rot,2}(x): Re-upload the same 80 features with a different rotation pattern [R_z, R_x, R_z, R_x, ...].
          5. U_{ge,2}: Apply a second global entangling layer using a complete graph of CZ gates.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # First rotation layer: U_{rot,1}(x)
        # Each qubit q gets 8 rotations with feature index: q + n_qubits * r for r = 0,...,7
        for q in range(self.n_qubits):
            for r in range(8):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                # Use cyclic pattern for U_{rot,1}: [R_x, R_y, R_x, R_y, ...]
                if r % 2 == 0:
                    qml.RX(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])
        
        # First global entanglement layer U_{ge,1}: complete graph of CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Apply fixed qubit re-mapping operator P via the sequence of SWAP gates
        for (i, j) in self.swap_gates:
            qml.SWAP(wires=[i, j])
        
        # Second rotation layer: U_{rot,2}(x)
        # Re-upload the same 80 features using a different cyclic pattern: [R_z, R_x, R_z, R_x, ...]
        for q in range(self.n_qubits):
            for r in range(8):
                feature_index = q + self.n_qubits * r
                angle = np.pi * x[feature_index]
                if r % 2 == 0:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RX(phi=angle, wires=[q])
        
        # Second global entanglement layer U_{ge,2}: complete graph of CZ gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
