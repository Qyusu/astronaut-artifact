import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedLayeredRotationalPermutationFeatureMap(BaseFeatureMap):
    """
    Enhanced Layered Rotational Permutation Feature Map.

    This feature map embeds an 80-dimensional normalized input into a 10-qubit quantum state by sequentially
    processing the data in 8 layers that are grouped into 4 blocks. In each block the following operations are performed:
      1. An odd-indexed layer: For each qubit, apply an RX gate with angle = 2π * (feature value) using 10 features,
         then perform a ring-entanglement using CZ gates between neighboring qubits, and finally apply a fixed
         permutation (P_odd) to reconfigure the mapping of quantum states among the qubits.
      2. An even-indexed layer: For each qubit, apply an RY gate with angle = 2π * (feature value) using the next 10
         features, then perform a ring entanglement, and then apply a second fixed permutation (P_even).
      3. A constant RZ rotation with a fixed phase (π/4) is applied on all qubits after the pair of layers.

    After all 4 blocks (8 layers in total), a global entanglement layer is applied in a star configuration,
    where the first (center) qubit is entangled with every other qubit using CZ gates.

    The fixed permutation operators are non-trainable and are defined as simple cyclic shifts. In particular, for a
    system with n_qubits (default 10):
      - P_odd performs a left cyclic shift by 1: [1, 2, 3, ..., n_qubits-1, 0]
      - P_even performs a right cyclic shift by 1: [n_qubits-1, 0, 1, ..., n_qubits-2]

    The input vector is expected to have length = n_qubits * 8 (i.e., 80 when n_qubits=10).

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Total number of layers is fixed to 8 (80 features / n_qubits)
        self.n_layers: int = 8
        # Group layers into 4 blocks; each block has two layers (odd and even)
        self.n_blocks: int = 4
        
        # Define fixed permutation orders based on cyclic shifts
        # For odd permutation: left cyclic shift by 1
        self.perm_odd = list(range(1, self.n_qubits)) + [0]
        # For even permutation: right cyclic shift by 1
        self.perm_even = [self.n_qubits - 1] + list(range(0, self.n_qubits - 1))
        
        # Constant RZ rotation angle applied after each block
        self.constant_rz_angle: float = np.pi / 4

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Enhanced Layered Rotational Permutation Feature Map.

        The 80-dimensional input is divided into 8 layers (4 blocks). For each block:
          (a) Odd layer:
             - Apply RX rotations on each qubit with angle = 2π * feature using features [10*(2k) ... 10*(2k)+9].
             - Apply a ring entanglement (CZ between neighboring qubits with periodic boundary conditions).
             - Apply a fixed permutation P_odd using SWAP gates.
          (b) Even layer:
             - Apply RY rotations with angles = 2π * feature using features [10*(2k+1) ... 10*(2k+1)+9].
             - Apply ring entanglement.
             - Apply a fixed permutation P_even using SWAP gates.
          (c) Apply a constant RZ rotation of π/4 on each qubit.

        Finally, a star-configured global entanglement is applied: the first qubit (in the current ordering) is
        entangled with every other qubit using CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits*8,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (n_qubits*8), but got {x.shape[0]}.")
        
        # Maintain a list representing the current mapping of logical qubits to physical wires.
        current_wires = list(range(self.n_qubits))
        
        # Helper function: ring entanglement using CZ gates in a cyclic (ring) topology.
        def ring_entanglement(wires_list: list) -> None:
            n = len(wires_list)
            for i in range(n):
                next_i = (i + 1) % n
                qml.CZ(wires=[wires_list[i], wires_list[next_i]])
        
        # Helper function: apply a permutation to the current wires using SWAP gates.
        # The permutation is given by the target_order list. This function modifies wires_list in place.
        def apply_permutation(target_order: list, wires_list: list) -> None:
            n = len(wires_list)
            for i in range(n):
                if wires_list[i] != target_order[i]:
                    # Find index j such that wires_list[j] should be in position i
                    j = wires_list.index(target_order[i])
                    qml.SWAP(wires=[wires_list[i], wires_list[j]])
                    # Swap the positions in the list
                    wires_list[i], wires_list[j] = wires_list[j], wires_list[i]

        # Process the input in 4 blocks; each block consists of 2 layers (odd and even) and a constant phase rotation
        for block in range(self.n_blocks):
            # Odd layer (RX rotations)
            start_idx = self.n_qubits * (2 * block)  # features for odd layer
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(x[start_idx + q])
                qml.RX(phi=angle, wires=[current_wires[q]])
            
            # Apply ring entanglement (CZ) on the current ordering
            ring_entanglement(current_wires)
            
            # Apply fixed permutation P_odd:
            # Compute the target order based on current ordering and the fixed permutation mapping
            target_order = [current_wires[self.perm_odd[i]] for i in range(self.n_qubits)]
            apply_permutation(target_order, current_wires)
            
            # Even layer (RY rotations)
            start_idx = self.n_qubits * (2 * block + 1)  # features for even layer
            for q in range(self.n_qubits):
                angle = 2 * np.pi * float(x[start_idx + q])
                qml.RY(phi=angle, wires=[current_wires[q]])
            
            # Apply ring entanglement
            ring_entanglement(current_wires)
            
            # Apply fixed permutation P_even
            target_order = [current_wires[self.perm_even[i]] for i in range(self.n_qubits)]
            apply_permutation(target_order, current_wires)
            
            # Apply constant RZ rotation of π/4 on each qubit
            for q in range(self.n_qubits):
                qml.RZ(phi=self.constant_rz_angle, wires=[current_wires[q]])
        
        # Final global entanglement in a star configuration: use the first qubit as the center
        center = current_wires[0]
        for wire in current_wires[1:]:
            qml.CZ(wires=[center, wire])
        
        # Circuit construction complete. No measurement operations are included.