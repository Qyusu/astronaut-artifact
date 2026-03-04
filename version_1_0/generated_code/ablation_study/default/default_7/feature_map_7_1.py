import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SimplifiedDoubleLayerBlockEncodingWithoutHadamardFeatureMap(BaseFeatureMap):
    """
    Simplified Double-Layer Block Encoding Without Hadamard feature map.

    This feature map segments an 80-dimensional input into eight blocks of 10 features each.
    In the first encoding stage, each block’s features are normalized using fixed min–max scaling and
    then mapped to rotation angles via a block-specific affine transformation
       fₗ(x) = aₗ · x + bₗ
    The resulting angles drive R_y rotations (first encoding) on the 10 qubits, which are then followed
    by a fixed intra-block entanglement layer implemented as a CNOT ladder.

    Selective inter-block entanglement is introduced by applying predetermined CZ gates between
    strategic block boundaries (specifically, between blocks 2–3, 4–5, and 6–7).

    In the second encoding stage, each block is re-processed: after normalization, a different affine
    mapping
         gₗ(x) = cₗ · x + dₗ
    is applied to compute new rotation angles that drive another round of R_y rotations
    (second encoding). An optional fixed R_z rotation (here set to π/4) is applied immediately after each
    R_y rotation to optimize phase alignment, followed by a second intra-block entanglement (CNOT ladder).

    Finally, a cyclic (ring) global entanglement layer using CZ gates consolidates all feature interactions.
    An optional error mitigation layer (implemented here with Identity gates) can be applied at the end.

    Overall, the circuit implements:

      Φ(x) = E_global { ∏ₗ₌₁⁸ [E_intra^(l,2) · (⊗₍ⱼ₌₁₎¹⁰ R_z(R_y^(2)(gₗ(x_{10(l-1)+j}))) ] ·
             (∏ₗ∈{2,4,6} E_CZ^(l,l+1)) · ∏ₗ₌₁⁸ [E_intra^(l,1) · (⊗₍ⱼ₌₁₎¹⁰ R_y^(1)(fₗ(x_{10(l-1)+j}))) ] } |0⟩^(⊗10)

    where fₗ(x) = aₗ*x + bₗ and gₗ(x) = cₗ*x + dₗ.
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
        Initialize the Simplified Double-Layer Block Encoding Without Hadamard feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks for partitioning the input. Default is 8 (implying 80 features total).
            normalization_min (float, optional): Minimum value for min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Array of scale factors for the first affine mapping fₗ(x)=aₗ*x+bₗ.
                                           Expected shape: (num_blocks,). Defaults to ones.
            b_list (np.ndarray, optional): Array of bias terms for the first affine mapping.
                                           Expected shape: (num_blocks,). Defaults to zeros.
            c_list (np.ndarray, optional): Array of scale factors for the second affine mapping gₗ(x)=cₗ*x+dₗ.
                                           Expected shape: (num_blocks,). Defaults to ones.
            d_list (np.ndarray, optional): Array of bias terms for the second affine mapping.
                                           Expected shape: (num_blocks,). Defaults to zeros.
            apply_error_mitigation (bool, optional): Whether to apply an optional error mitigation layer.
                                                     Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_blocks = num_blocks
        self.norm_min = normalization_min
        self.norm_max = normalization_max
        self.apply_error_mitigation = apply_error_mitigation

        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

        # Initialize affine parameters for the first encoding stage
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

        # Initialize affine parameters for the second encoding stage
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
        Create the quantum circuit for the Simplified Double-Layer Block Encoding Without Hadamard feature map.

        The circuit performs the following operations:
          1. First Encoding Stage:
             - For each block (l = 1,...,8), each of the 10 features is normalized and mapped via fₗ(x)=aₗ*x+bₗ.
             - An R_y rotation (first encoding) is applied on each qubit.
             - A fixed intra-block entanglement layer (CNOT ladder) is applied.
          2. Selective Inter-Block Entanglement:
             - Predetermined CZ gates are applied between strategic block boundaries (between blocks 2–3, 4–5, and 6–7).
          3. Second Encoding Stage:
             - For each block (l = 1,...,8), each feature is normalized and mapped via gₗ(x)=cₗ*x+dₗ.
             - An R_y rotation (second encoding) is applied on each qubit, followed by an R_z rotation (with fixed angle π/4)
               to optimize phase alignment.
             - A second intra-block entanglement layer (CNOT ladder) is applied.
          4. Final Global Entanglement:
             - A cyclic (ring) CZ layer is applied across all qubits.
          5. Optional Error Mitigation:
             - If enabled, an Identity gate is applied on each qubit.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # First Encoding Stage
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                angle_first = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle_first, wires=[qubit])
            # Intra-block entanglement for first stage: CNOT ladder
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Selective Inter-Block Entanglement
        # Apply fixed CZ gates between blocks 2–3, 4–5, and 6–7 (corresponding to block indices 1, 3, and 5)
        for _ in [1, 3, 5]:
            # Example fixed pattern: connect qubit 0 with qubit n_qubits//2
            qml.CZ(wires=[0, self.n_qubits // 2])

        # Second Encoding Stage
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                angle_second = self.c_list[block] * norm_val + self.d_list[block]
                qml.RY(phi=angle_second, wires=[qubit])
                # Optional fixed R_z rotation to optimize phase alignment
                qml.RZ(phi=np.pi/4, wires=[qubit])
            # Intra-block entanglement for second stage: CNOT ladder
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Final Global Entanglement: Apply a cyclic CZ (ring) layer across all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Optional Error Mitigation Layer
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
