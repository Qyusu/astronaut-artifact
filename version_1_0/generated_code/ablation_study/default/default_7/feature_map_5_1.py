import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class DoubleLayerEnhancedBlockEncodingWithSequentialInterBlockFusionFeatureMap(BaseFeatureMap):
    """
    Double-Layer Enhanced Block Encoding with Sequential Inter-block Fusion feature map.

    This feature map processes an 80-dimensional input by partitioning it into eight blocks of 10 features each.
    For each block l (l = 1,...,8), the features x_{10(l-1)+j} are first normalized by fixed min–max scaling
    and then mapped to rotation angles using an affine function for the first layer:

        f_l(x) = a_l * x + b_l

    An RY rotation with angle f_l(x) is applied on each of the 10 qubits, followed by an intra-block entanglement
    layer (implemented as a fixed CNOT ladder) to capture local correlations.

    Next, a second encoding stage is performed on the same block using a different affine mapping:

        g_l(x) = c_l * x + d_l

    which is applied via RY rotations followed by a second intra-block entanglement layer (a second CNOT ladder).

    To fuse local representations into a global one, selective inter-block entanglement layers are applied at block
    transitions (specifically, between blocks 2–3, 4–5, and 6–7) using fixed CZ gates.

    Finally, an overall global entanglement layer (a cyclic pattern of CZ gates) is applied to finalize the mixing.

    The complete circuit is given by:

      Φ(x) = E_global [ ∏_{l=1}^{8} ( E'_{intra}^{(l)} ⋅ (⊗_{j=1}^{10} RY^{(2)}(c_l * norm(x_{10(l-1)+j}) + d_l) ) )
               ⋅ (∏_{l∈{2,4,6}} E_{CZ}^{(l,l+1)}) ⋅ (∏_{l=1}^{8} ( E_{intra}^{(l)} ⋅ (⊗_{j=1}^{10} RY^{(1)}(a_l * norm(x_{10(l-1)+j}) + b_l) ) ) ) ] |0>^(⊗10)

    where norm(x) = (x - normalization_min) / (normalization_max - normalization_min).
    All parameters (a_l, b_l for the first round and c_l, d_l for the second round) are determined offline
    and provided as non-trainable fixed values.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 num_blocks: int = 8,
                 normalization_min: float = 0.0,
                 normalization_max: float = 1.0,
                 a_list: Optional[np.ndarray] = None,
                 b_list: Optional[np.ndarray] = None,
                 c_list: Optional[np.ndarray] = None,
                 d_list: Optional[np.ndarray] = None,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Double-Layer Enhanced Block Encoding with Sequential Inter-block Fusion feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the input. Default is 8 (implying 80 features total).
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Array of scale factors for the first affine mapping f_l(x) = a_l*x + b_l,
                                           one per block. Expected shape: (num_blocks,).
                                           If None, defaults to an array of ones.
            b_list (np.ndarray, optional): Array of bias terms for the first affine mapping. If None, defaults to zeros.
            c_list (np.ndarray, optional): Array of scale factors for the second affine mapping g_l(x) = c_l*x + d_l.
                                           If None, defaults to an array of ones.
            d_list (np.ndarray, optional): Array of bias terms for the second affine mapping. If None, defaults to zeros.
            apply_error_mitigation (bool, optional): Whether to apply an optional fixed error mitigation layer. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_blocks = num_blocks
        self.normalization_min = normalization_min
        self.normalization_max = normalization_max
        self.apply_error_mitigation = apply_error_mitigation

        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

        # Initialize affine parameters for the first encoding round
        if a_list is None:
            self.a_list = np.ones(self.num_blocks)
        else:
            if len(a_list) != self.num_blocks:
                raise ValueError(f"a_list must have length {self.num_blocks}.")
            self.a_list = np.array(a_list)

        if b_list is None:
            self.b_list = np.zeros(self.num_blocks)
        else:
            if len(b_list) != self.num_blocks:
                raise ValueError(f"b_list must have length {self.num_blocks}.")
            self.b_list = np.array(b_list)

        # Initialize affine parameters for the second encoding round
        if c_list is None:
            self.c_list = np.ones(self.num_blocks)
        else:
            if len(c_list) != self.num_blocks:
                raise ValueError(f"c_list must have length {self.num_blocks}.")
            self.c_list = np.array(c_list)

        if d_list is None:
            self.d_list = np.zeros(self.num_blocks)
        else:
            if len(d_list) != self.num_blocks:
                raise ValueError(f"d_list must have length {self.num_blocks}.")
            self.d_list = np.array(d_list)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Double-Layer Enhanced Block Encoding with Sequential Inter-block Fusion feature map.

        The circuit sequentially processes 8 blocks (each with 10 features) on the same set of qubits.
        For each block:
          1. The 10 features are normalized using fixed min–max scaling.
          2. First-round RY rotations are applied using the affine mapping f_l(x) = a_l*x + b_l.
          3. An intra-block entanglement layer (CNOT ladder) is applied.
          4. Second-round RY rotations are applied using the affine mapping g_l(x) = c_l*x + d_l.
          5. A second intra-block entanglement layer (CNOT ladder) is applied.
          6. For blocks 2, 4, and 6 (0-indexed: 1, 3, 5), a selective inter-block entanglement layer using CZ gates
             is applied to fuse adjacent blocks.
        Finally, an overall global entanglement layer is applied via a cyclic CZ pattern.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # Loop over each block
        for block in range(self.num_blocks):
            # First encoding round for the current block
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit
                # Fixed min–max normalization
                normalized_value = (x[feature_index] - self.normalization_min) / (self.normalization_max - self.normalization_min)
                # Compute rotation angle using the first affine function f_l(x) = a_l * x + b_l
                angle1 = self.a_list[block] * normalized_value + self.b_list[block]
                qml.RY(phi=angle1, wires=[qubit])
            
            # Apply first intra-block entanglement (CNOT ladder)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Second encoding round for the same block
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit
                normalized_value = (x[feature_index] - self.normalization_min) / (self.normalization_max - self.normalization_min)
                # Compute rotation angle using the second affine function g_l(x) = c_l * x + d_l
                angle2 = self.c_list[block] * normalized_value + self.d_list[block]
                qml.RY(phi=angle2, wires=[qubit])
            
            # Apply second intra-block entanglement (CNOT ladder)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply selective inter-block entanglement after blocks 2, 4, and 6 (0-indexed: 1, 3, 5)
            if block in {1, 3, 5}:
                half = self.n_qubits // 2
                for i in range(half):
                    qml.CZ(wires=[i, i + half])
        
        # Apply overall global entanglement (cyclic CZ pattern across all qubits)
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # Optional error mitigation layer (placeholder using Identity operations)
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
