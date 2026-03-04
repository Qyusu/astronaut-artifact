import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterwovenMultiAxisGlobalFeatureMap(BaseFeatureMap):
    """
    Interwoven Multi-Axis Global Feature Map.

    This feature map encodes an 80-dimensional input (assumed to be normalized in [0, 1]) into a 10-qubit quantum state.
    The mapping is performed in 8 layers grouped into 4 blocks. In each block, the following operations are executed:
      1. An odd-numbered layer (layer index 2k-1) applies RY rotations on each qubit using angles computed as 2π times a permuted
         feature value. A fixed permutation (P_odd) is then applied to the qubit ordering, after a local ring entanglement
         (implemented by CZ gates between neighboring qubits in a cyclic topology).
      2. An even-numbered layer (layer index 2k) applies RX rotations on each qubit using 2π-scaled permuted feature values, followed
         by a similar local ring entanglement and a fixed permutation (P_even).
      3. After each block (i.e. after the even-numbered layer), a constant RZ rotation with angle π/6 is applied on all qubits.

    Finally, a global entanglement stage is executed via complete pairwise CZ gates to fuse the locally encoded states.

    The fixed permutation of feature indices is implemented through a function f(l, q), where l is the 1-indexed layer and q
    is the qubit index (0-indexed):

      f(l, q) = (l - 1) * n_qubits + ((q + (l - 1)) mod n_qubits).

    In addition, fixed SWAP-based permutation operations modify the physical qubit ordering:
      - For odd layers, a left cyclic shift is applied (P_odd).
      - For even layers, a right cyclic shift is applied (P_even).

    Args:
        n_qubits (int, optional): Number of qubits to use. Defaults to 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # The total number of layers is fixed to 8 (80 features / n_qubits)
        self.n_layers: int = 8
        # Group layers into 4 blocks (each block has 2 layers)
        self.n_blocks: int = 4
        
        # Constant RZ rotation angle applied after every two layers
        self.constant_rz_angle: float = np.pi / 6

    def _permuted_feature_index(self, layer: int, qubit: int) -> int:
        """
        Compute the permuted feature index for a given layer and qubit.
        The layer parameter is 1-indexed.

        Args:
            layer (int): The current layer (1-indexed).
            qubit (int): The qubit index (0-indexed).

        Returns:
            int: The index in the input vector x to be used for this qubit in this layer.
        """
        return (layer - 1) * self.n_qubits + ((qubit + (layer - 1)) % self.n_qubits)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Interwoven Multi-Axis Global Feature Map.

        The 80-dimensional input x is divided into 8 sequential layers (grouped into 4 blocks). For each block:
          - In the odd layer (layer index = 2k - 1), RY rotations are applied on each qubit with angles 2π * x[f(2k-1, q)].
          - In the even layer (layer index = 2k), RX rotations are applied with angles 2π * x[f(2k, q)].
          - After each rotation layer, a local ring entanglement is performed via CZ gates on neighboring qubits
            (with periodic boundary conditions), followed by a fixed permutation of the qubit ordering.
          - After the two layers of a block, a constant RZ rotation of π/6 is applied on all qubits.

        Finally, a complete pairwise CZ (global entanglement) is applied to all qubit pairs.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * self.n_layers  # 10 * 8 = 80
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be of length {expected_features} (n_qubits * n_layers), but got {x.shape[0]}.")
        
        # Initialize the current mapping of logical qubits to physical wires
        current_wires = list(range(self.n_qubits))
        
        # Helper function: apply ring entanglement using CZ gates in a cyclic (ring) topology
        def ring_entanglement(wires_list: list) -> None:
            n = len(wires_list)
            for i in range(n):
                next_i = (i + 1) % n
                qml.CZ(wires=[wires_list[i], wires_list[next_i]])
        
        # Helper function: apply a permutation to the current wires using SWAP gates
        def apply_permutation(target_order: list, wires_list: list) -> None:
            n = len(wires_list)
            for i in range(n):
                if wires_list[i] != target_order[i]:
                    j = wires_list.index(target_order[i])
                    qml.SWAP(wires=[wires_list[i], wires_list[j]])
                    wires_list[i], wires_list[j] = wires_list[j], wires_list[i]
        
        # Process the 4 blocks (each block consists of 2 layers)
        for block in range(1, self.n_blocks + 1):
            # ---- Odd layer (layer index = 2k - 1) ----
            odd_layer = 2 * block - 1  # 1-indexed layer
            # Apply RY rotations using permuted feature indices
            for q in range(self.n_qubits):
                feature_index = self._permuted_feature_index(odd_layer, q)
                angle = 2 * np.pi * float(x[feature_index])
                qml.RY(phi=angle, wires=[current_wires[q]])
            
            # Apply local ring entanglement on current ordering
            ring_entanglement(current_wires)
            
            # Apply fixed permutation P_odd: left cyclic shift
            target_order = current_wires[1:] + current_wires[:1]
            apply_permutation(target_order, current_wires)
            
            # ---- Even layer (layer index = 2k) ----
            even_layer = 2 * block  # 1-indexed layer
            # Apply RX rotations using permuted feature indices
            for q in range(self.n_qubits):
                feature_index = self._permuted_feature_index(even_layer, q)
                angle = 2 * np.pi * float(x[feature_index])
                qml.RX(phi=angle, wires=[current_wires[q]])
            
            # Apply local ring entanglement
            ring_entanglement(current_wires)
            
            # Apply fixed permutation P_even: right cyclic shift
            target_order = current_wires[-1:] + current_wires[:-1]
            apply_permutation(target_order, current_wires)
            
            # After each block (i.e., after two layers), apply a constant RZ rotation of π/6 on all qubits
            for q in range(self.n_qubits):
                qml.RZ(phi=self.constant_rz_angle, wires=[current_wires[q]])
        
        # Final Global Entanglement: apply complete pairwise CZ gates over all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[current_wires[i], current_wires[j]])
        
        # Circuit construction complete. No measurement operations are included.