import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class ConservativeModularBlockEncodingWithSimplifiedInterBlockEntanglementFeatureMap(BaseFeatureMap):
    """
    Conservative Modular Block Encoding with Simplified Inter-Block Entanglement feature map.

    This feature map segments an 80-dimensional input into eight blocks (each with 10 features), which are
    organized into two modules (Module A: blocks 1–4; Module B: blocks 5–8). For each block l,
    features are first normalized using fixed min–max scaling and then mapped to rotation angles via a
    block-specific affine function:

         f_l(x) = a_l * x + b_l

    The parameters a_l and b_l are calibrated offline to ensure that the rotation angles remain within
    an optimal operational range. An R_y rotation is applied on each qubit using the computed angle,
    followed by an optional conditional phase adjustment using an R_z rotation with angle
         δ_l * f_l(x)
    (where δ_l is also calibrated offline). Each block's qubits are then entangled via a fixed intra-block
    CNOT ladder. Subsequently, a modular entanglement layer is applied which uses a cyclic CZ pattern within
    each module (Module A: qubits 0–4, Module B: qubits 5–9) and a single bridging CZ gate between the modules
    (e.g., connecting block 4 to block 5) to promote essential global correlations.

    Finally, a global cyclic entanglement layer is applied across all qubits, and a shallow residual encoding
    layer follows. In the residual stage, each block is re-encoded via a second fixed affine mapping
         g_l(x) = c_l * x + d_l
    using additional R_y rotations, which consolidates residual correlations. An optional error mitigation
    layer (using Identity operations as placeholders) can be appended.

    The overall circuit is given by:

      Φ(x) = E_final { [∏ₗ₌₁⁸ (E_intra^(l) · (⊗ⱼ₌₁¹⁰ R_y(f_l(x₍₁₀(l-1)+j₎)) R_z(δ_l · f_l(x₍₁₀(l-1)+j₎)))] · E_modular^(CZ) }
              · [∏ₗ₌₁⁸ (⊗ⱼ₌₁¹⁰ R_y(g_l(x₍₁₀(l-1)+j₎)))] |0⟩^(⊗10)

    where E_intra^(l) is the fixed intra-block CNOT ladder, and E_modular^(CZ) applies cyclic CZ
    gates within each module along with a bridging CZ (e.g., between qubit 4 and qubit 5).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 num_blocks: int = 8,
                 normalization_min: float = 0.0,
                 normalization_max: float = 1.0,
                 a_list: Optional[np.ndarray] = None,
                 b_list: Optional[np.ndarray] = None,
                 delta_list: Optional[np.ndarray] = None,
                 c_list: Optional[np.ndarray] = None,
                 d_list: Optional[np.ndarray] = None,
                 inter_block_indices: Optional[List[int]] = None,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Conservative Modular Block Encoding with Simplified Inter-Block Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks for partitioning the input. Must satisfy n_qubits * num_blocks = 80.
                                        Default is 8.
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Scale factors for the affine mapping f_l(x)=a_l*x+b_l for each block.
                                           Expected shape: (num_blocks,). Defaults to an array of ones.
            b_list (np.ndarray, optional): Bias terms for the affine mapping f_l(x)=a_l*x+b_l for each block.
                                           Expected shape: (num_blocks,). Defaults to an array of zeros.
            delta_list (np.ndarray, optional): Multiplicative factors for the conditional phase adjustment in R_z, 
                                           applied as R_z(δ_l * f_l(x)). Expected shape: (num_blocks,).
                                           Defaults to an array of ones.
            c_list (np.ndarray, optional): Scale factors for the second affine mapping g_l(x)=c_l*x+d_l for each block.
                                           Expected shape: (num_blocks,). Defaults to an array of ones.
            d_list (np.ndarray, optional): Bias terms for the second affine mapping g_l(x)=c_l*x+d_l for each block.
                                           Expected shape: (num_blocks,). Defaults to an array of zeros.
            inter_block_indices (List[int], optional): List of block indices (0-indexed) after which to apply a bridging CZ gate.
                                           For example, [1, 3, 5] corresponds to bridging between blocks 2–3, 4–5, and 6–7.
                                           Defaults to [1, 3, 5].
            apply_error_mitigation (bool, optional): Whether to apply an optional error mitigation layer using Identity gates.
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

        # Initialize affine parameters for the first encoding stage (f_l)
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

        # Initialize delta parameters for the conditional R_z rotations
        if delta_list is None:
            self.delta_list = np.ones(self.num_blocks)
        else:
            if len(delta_list) != self.num_blocks:
                raise ValueError(f"delta_list must have length {self.num_blocks}.")
            self.delta_list = np.array(delta_list)

        # Initialize affine parameters for the residual (second) encoding stage (g_l)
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

        # Set default inter-block indices if not provided
        if inter_block_indices is None:
            self.inter_block_indices = [1, 3, 5]
        else:
            self.inter_block_indices = inter_block_indices

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Clustered Conditional Phase Encoding with Shallow Residual Layer feature map.

        The circuit executes the following steps:
          1. First Encoding Stage (per block):
             - For each block l (l = 0,...,7), the 10 features are normalized using fixed min–max scaling.
             - Each feature is mapped via f_l(x) = a_l * norm(x) + b_l to determine the R_y rotation angle,
               and a conditional phase adjustment is applied with R_z(δ_l * f_l(x)).
             - A fixed intra-block entanglement is applied via a CNOT ladder across the 10 qubits.
             - At block boundaries specified by inter_block_indices, a bridging CZ gate is applied.
          2. Global Entanglement Stage:
             - A cyclic (ring) CZ layer is applied across all qubits to fuse the block-level encodings.
          3. Shallow Residual Encoding Stage:
             - For each block, features are re-normalized and mapped via g_l(x) = c_l * norm(x) + d_l,
               with an R_y rotation applied to consolidate residual correlations.
          4. Optional Error Mitigation:
             - If enabled, an Identity gate is applied on each qubit.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # First Encoding Stage: Process each block sequentially
        for block in range(self.num_blocks):
            # Process the 10 features for the current block
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                # Compute the first-stage rotation angle using the affine mapping f_l(x)
                angle_f = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle_f, wires=[qubit])
                # Apply conditional phase adjustment with R_z
                qml.RZ(phi=self.delta_list[block] * angle_f, wires=[qubit])
            
            # Intra-block entanglement: Apply a fixed CNOT ladder
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply bridging CZ if the current block index is in inter_block_indices
            if block in self.inter_block_indices:
                # Example fixed bridging: connect qubit 0 and qubit n_qubits//2
                qml.CZ(wires=[0, self.n_qubits // 2])

        # Global Entanglement Stage: Apply a cyclic (ring) CZ layer over all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Shallow Residual Encoding Stage: Process each block again
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                angle_g = self.c_list[block] * norm_val + self.d_list[block]
                qml.RY(phi=angle_g, wires=[qubit])

        # Optional Error Mitigation Layer
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
