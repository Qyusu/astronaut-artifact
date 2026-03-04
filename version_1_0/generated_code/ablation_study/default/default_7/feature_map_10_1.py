import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class MutualInformationAugmentedSpectralBlockEncodingWithPostGlobalResidualCorrectionFeatureMap(BaseFeatureMap):
    """
    Mutual Information Augmented Spectral Block Encoding with Post-Global Residual Correction feature map.

    This feature map resegments an 80-dimensional input into eight blocks (each of 10 features) as determined
    via spectral clustering augmented by mutual information analysis. In each block, fixed min–max normalization
    is applied and features are encoded via a block-specific affine mapping

        f_l(x) = a_l * x + b_l

    to determine the rotation angles for R_y gates. Immediately following these rotations, a fixed R_z rotation with
    phase δ_{l,1} is applied to adjust phase. Thereafter, a shallow residual encoding within the block is performed
    via an additional R_y rotation governed by a second affine mapping

        g_l(x) = c_l * x + d_l

    and a subsequent fixed R_z rotation with phase δ_{l,2} further refines the phase alignment. Intra-block entanglement
    is enforced through fixed CNOT ladders acting on the 10 qubits (the same for every block).

    After processing all blocks, a global entanglement layer is applied using a cyclic (ring) pattern of CZ gates.
    Finally, a post-global residual correction layer is implemented by applying an additional R_y rotation with a
    fixed angle (residual_angle) on each qubit, which consolidates any remaining correlations.

    All parameters (a_l, b_l, c_l, d_l, δ_{l,1}, δ_{l,2}, and the residual_angle) are fixed and determined offline,
    potentially with dynamic weight-sharing among blocks exhibiting similar spectral characteristics, ensuring a
    strictly linear, non-trainable encoding process suitable for NISQ devices.

    The overall circuit is given by:

      Φ(x) = E_res · E_global · ∏_{l=1}^{8} [ E_CNOT^(l) · (⊗_{j=1}^{10} ( R_z(δ_{l,2}) · R_y(g_l(x_{10(l-1)+j})) · R_z(δ_{l,1}) · R_y(f_l(x_{10(l-1)+j})) ) ) ] |0⟩^(⊗10)

    where E_CNOT^(l) is the intra-block CNOT ladder, E_global is a cyclic CZ network across all qubits, and
    E_res is the post-global residual correction layer.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 num_blocks: int = 8,
                 normalization_min: float = 0.0,
                 normalization_max: float = 1.0,
                 a_list: Optional[np.ndarray] = None,
                 b_list: Optional[np.ndarray] = None,
                 delta1_list: Optional[np.ndarray] = None,
                 c_list: Optional[np.ndarray] = None,
                 d_list: Optional[np.ndarray] = None,
                 delta2_list: Optional[np.ndarray] = None,
                 residual_angle: float = np.pi / 8,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Mutual Information Augmented Spectral Block Encoding with Post-Global Residual Correction feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the input (must satisfy n_qubits * num_blocks = 80). Default is 8.
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Scale factors for the first affine mapping f_l(x) = a_l * x + b_l for each block.
                                           Expected shape: (num_blocks,). Defaults to ones.
            b_list (np.ndarray, optional): Bias terms for the first affine mapping. Expected shape: (num_blocks,). Defaults to zeros.
            delta1_list (np.ndarray, optional): Fixed R_z rotation angles for the first phase adjustment per block.
                                                Expected shape: (num_blocks,). Defaults to π/4 for each block.
            c_list (np.ndarray, optional): Scale factors for the second (residual) affine mapping g_l(x) = c_l * x + d_l for each block.
                                           Expected shape: (num_blocks,). Defaults to ones.
            d_list (np.ndarray, optional): Bias terms for the second affine mapping. Expected shape: (num_blocks,). Defaults to zeros.
            delta2_list (np.ndarray, optional): Fixed R_z rotation angles for the second phase adjustment per block.
                                                Expected shape: (num_blocks,). Defaults to π/4 for each block.
            residual_angle (float, optional): Fixed rotation angle for the post-global residual correction layer. Default is π/8.
            apply_error_mitigation (bool, optional): Whether to apply an optional error mitigation layer using Identity gates. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_blocks = num_blocks
        self.norm_min = normalization_min
        self.norm_max = normalization_max
        self.residual_angle = residual_angle
        self.apply_error_mitigation = apply_error_mitigation

        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

        # Initialize parameters for the first affine mapping f_l(x) = a_l*x + b_l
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

        # Initialize first phase adjustment rotation angles δ_{l,1}
        if delta1_list is None:
            self.delta1_list = np.full(self.num_blocks, np.pi / 4)
        else:
            if len(delta1_list) != self.num_blocks:
                raise ValueError(f"delta1_list must have length {self.num_blocks}.")
            self.delta1_list = np.array(delta1_list)

        # Initialize parameters for the second (residual) affine mapping g_l(x)=c_l*x+d_l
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

        # Initialize second phase adjustment rotation angles δ_{l,2}
        if delta2_list is None:
            self.delta2_list = np.full(self.num_blocks, np.pi / 4)
        else:
            if len(delta2_list) != self.num_blocks:
                raise ValueError(f"delta2_list must have length {self.num_blocks}.")
            self.delta2_list = np.array(delta2_list)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The circuit processes the input in 8 blocks (each with 10 features) as follows:
          For each block l (l = 0, …, 7):
            - Normalize each feature: norm(x) = (x - normalization_min) / (normalization_max - normalization_min).
            - Apply an R_y rotation with angle f_l(x) = a_l * norm(x) + b_l.
            - Apply a fixed R_z rotation with angle δ_{l,1}.
            - Apply a second R_y rotation with angle g_l(x) = c_l * norm(x) + d_l.
            - Apply a fixed R_z rotation with angle δ_{l,2}.
            - Apply a fixed intra-block entanglement layer using a CNOT ladder across the 10 qubits.
          After processing all blocks sequentially (on the same 10 qubits), a global cyclic CZ layer is applied.
          Finally, a post-global residual correction layer is applied by performing an R_y rotation with a fixed
          residual angle on all qubits.

        Optionally, an error mitigation layer (using Identity gates) is appended.

        Args:
            x (np.ndarray): An 80-dimensional input vector with each feature in a range that will be normalized.
        """
        # Process each block
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                # First affine mapping: f_l(x) = a_l * norm_val + b_l
                angle_f = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle_f, wires=[qubit])
                # First phase adjustment via fixed R_z rotation
                qml.RZ(phi=self.delta1_list[block], wires=[qubit])
                # Second (residual) affine mapping: g_l(x) = c_l * norm_val + d_l
                angle_g = self.c_list[block] * norm_val + self.d_list[block]
                qml.RY(phi=angle_g, wires=[qubit])
                # Second phase adjustment via fixed R_z rotation
                qml.RZ(phi=self.delta2_list[block], wires=[qubit])
            
            # Intra-block entanglement: fixed CNOT ladder among the 10 qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i+1])

        # Global entanglement: cyclic CZ layer across all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i+1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Post-global residual correction: apply fixed R_y rotation (with residual_angle) on all qubits
        for qubit in range(self.n_qubits):
            qml.RY(phi=self.residual_angle, wires=[qubit])

        # Optional error mitigation: apply Identity gate on each qubit
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
