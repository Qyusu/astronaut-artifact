import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List, Tuple


class HadamardEnhancedAffineCalibratedDoubleLayerBlockEncodingFeatureMap(BaseFeatureMap):
    """
    Hadamard-Enhanced Affine-Calibrated Double-Layer Block Encoding feature map.

    This feature map implements a two-stage encoding strategy on a 10-qubit simulator using an 80-dimensional input.
    The input is divided into eight blocks of 10 features each. For each block l (l = 1,...,8):

      1. First Encoding Stage:
         - Each feature is normalized using fixed min–max scaling, i.e.,
               norm(x) = (x - normalization_min) / (normalization_max - normalization_min).
         - A block-specific affine transformation is applied via
               fₗ(x) = aₗ · norm(x) + bₗ,
           and an R_y rotation (denoted R_y^(1)) is applied on each qubit.
         - A fixed intra-block entanglement layer is then implemented by a CNOT ladder.

      2. Inter-Block Entanglement:
         - A set of optimized cyclic Controlled‑Z (CZ) gates are applied connecting selected qubit pairs,
           effectively fusing the local encodings from different blocks.

      3. Hadamard Layer:
         - A Hadamard gate is applied on all qubits to uniformly redistribute the quantum amplitudes.

      4. Second Encoding Stage:
         - The same blocks are processed again; each feature is normalized as before and then transformed
           via a different affine function
               gₗ(x) = cₗ · norm(x) + dₗ,
           with an R_y rotation (denoted R_y^(2)) applied on each qubit.
         - A second intra-block entanglement layer (another CNOT ladder) follows.

      5. Final Global Entanglement:
         - A cyclic CZ entanglement layer is applied across all qubits to consolidate the state.

    Optionally, an error mitigation layer (e.g., using Identity gates) can be appended at the end.

    The overall circuit is:

      Φ(x) = E_global { [ ∏ₗ₌₁⁸ E_CNOT^(l,2) ( ⨂₍ⱼ₌₁₎¹⁰ R_y^(2)(gₗ(x₍₁₀(l-1)+j₎)) ) ] ·
               H^(⊗10) ·
               [ ( ∏ E_CZ^(cyclic) ) · ( ∏ₗ₌₁⁸ E_CNOT^(l,1) ( ⨂₍ⱼ₌₁₎¹⁰ R_y^(1)(fₗ(x₍₁₀(l-1)+j₎)) ) ) ] } |0⟩^(⊗10)

    where fₗ(x)=aₗ·x+bₗ and gₗ(x)=cₗ·x+dₗ, with all affine parameters calibrated offline.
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
                 inter_block_cz_pairs: Optional[List[Tuple[int, int]]] = None,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Hadamard-Enhanced Affine-Calibrated Double-Layer Block Encoding feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the input. Default is 8 (implying 80 features total).
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Array of scale factors for the first affine mapping fₗ(x)=aₗ·x+bₗ.
                                           Expected shape: (num_blocks,). Defaults to ones.
            b_list (np.ndarray, optional): Array of bias terms for the first affine mapping. Expected shape: (num_blocks,).
                                           Defaults to zeros.
            c_list (np.ndarray, optional): Array of scale factors for the second affine mapping gₗ(x)=cₗ·x+dₗ.
                                           Expected shape: (num_blocks,). Defaults to ones.
            d_list (np.ndarray, optional): Array of bias terms for the second affine mapping. Expected shape: (num_blocks,).
                                           Defaults to zeros.
            inter_block_cz_pairs (List[Tuple[int, int]], optional): List of qubit pairs for the cyclic inter-block CZ
                                           layer. If None, a default pattern is used.
            apply_error_mitigation (bool, optional): Flag to apply an optional error mitigation layer. Default is False.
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

        # Set default inter-block CZ pairs if not provided
        if inter_block_cz_pairs is None:
            # Default cyclic pattern: connect qubit 0 with 5, 1 with 6, 2 with 7, 3 with 8, and 4 with 9
            self.inter_block_cz_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.inter_block_cz_pairs = inter_block_cz_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hadamard-Enhanced Affine-Calibrated Double-Layer Block Encoding feature map.

        The circuit implements the following steps:
          1. First Encoding Stage (per block):
             - For each block l, normalize its 10 features and apply an R_y rotation using the affine mapping
               fₗ(x) = aₗ·x + bₗ, then apply an intra-block CNOT ladder.
          2. Inter-Block Entanglement:
             - Apply fixed cyclic CZ gates based on a predetermined pattern to fuse block-level correlations.
          3. Hadamard Layer:
             - Apply a Hadamard gate to all qubits.
          4. Second Encoding Stage (per block):
             - For each block l, normalize its 10 features and apply an R_y rotation using the affine mapping
               gₗ(x) = cₗ·x + dₗ, then apply a second intra-block CNOT ladder.
          5. Final Global Entanglement:
             - Apply a cyclic CZ layer across all qubits to consolidate the encoding.
          6. Optional Error Mitigation:
             - If enabled, apply an Identity gate on each qubit as a placeholder for error mitigation.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # First Encoding Stage: Process each block sequentially
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                # Fixed min–max normalization
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                # Compute rotation angle using the first affine mapping fₗ(x) = aₗ * norm(x) + bₗ
                angle = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle, wires=[qubit])
            # Intra-block entanglement: CNOT ladder
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Inter-Block Entanglement: Apply fixed CZ gates based on the preset pattern
        for (q1, q2) in self.inter_block_cz_pairs:
            qml.CZ(wires=[q1, q2])

        # Hadamard Layer: Apply Hadamard gate to all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Second Encoding Stage: Process each block sequentially
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                # Compute rotation angle using the second affine mapping gₗ(x) = cₗ * norm(x) + dₗ
                angle = self.c_list[block] * norm_val + self.d_list[block]
                qml.RY(phi=angle, wires=[qubit])
            # Second intra-block entanglement: CNOT ladder
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Final Global Entanglement: Apply a cyclic CZ layer across all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Optional Error Mitigation Layer
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
