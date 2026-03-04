import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class GranularPhaseSplitConditionalBlockEncodingWithPreGlobalResidualIntegrationFeatureMap(BaseFeatureMap):
    """
    Granular Phase-Split Conditional Block Encoding with Pre-Global Residual Integration feature map.

    This feature map segments an 80-dimensional input into eight homogeneous blocks (each with 10 features),
    typically determined via refined spectral clustering. Within each block, fixed min–max normalization is applied
    to each feature, and an affine mapping f_l(x) = a_l * x + b_l (with parameters a_l and b_l calibrated offline)
    is used to determine R_y rotation angles. Immediately after the R_y rotation, a first fixed R_z rotation with
    angle δ_{l,1} is applied to adjust the phase conditionally.

    Then, a shallow intra-block residual encoding layer is executed: the same normalized feature is remapped via a
    secondary affine function g_l(x) = c_l * x + d_l (with parameters c_l and d_l calibrated offline) to drive
    additional R_y rotations, which are followed by a second fixed R_z rotation with angle δ_{l,2}.

    Intra-block entanglement is enforced by applying a fixed CNOT ladder (scheduled in parallel) across the 10 qubits
    used for encoding each block. After processing all eight blocks sequentially on the 10-qubit register, a final
    global entanglement layer (implemented as a cyclic CZ gate network) fuses the encoded features.

    All fixed parameters (a_l, b_l, c_l, d_l, δ_{l,1} and δ_{l,2}) can be provided; otherwise, default values
    (with dynamic weight sharing across blocks if desired) are used. The design remains strictly non-trainable and
    linear, making it robust to noise and suitable for NISQ devices.

    Overall, the circuit implements:

      Φ(x) = E_global · ∏_{l=1}^{8} [ E_{CNOT}^{(l,parallel)} · (⊗_{j=1}^{10} ( R_z(δ_{l,2}) · R_y(g_l(x_{10(l-1)+j})) · R_z(δ_{l,1}) · R_y(f_l(x_{10(l-1)+j})) )) ] |0⟩^(⊗10)

    where E_global denotes the final global entanglement layer (cyclic CZ gates across all qubits).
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
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Granular Phase-Split Conditional Block Encoding with Pre-Global Residual Integration feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            num_blocks (int, optional): Number of blocks into which the 80-dimensional input is segmented.
                                         Must satisfy n_qubits * num_blocks = 80. Default is 8.
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Scale factors for the first affine mapping f_l(x)=a_l*x+b_l for each block.
                                           Expected shape: (num_blocks,). Defaults to ones.
            b_list (np.ndarray, optional): Bias terms for the first affine mapping. Expected shape: (num_blocks,).
                                           Defaults to zeros.
            delta1_list (np.ndarray, optional): Fixed R_z rotation angles for the first phase adjustment per block.
                                               Expected shape: (num_blocks,). Defaults to π/4 for each block.
            c_list (np.ndarray, optional): Scale factors for the second affine mapping g_l(x)=c_l*x+d_l for each block.
                                           Expected shape: (num_blocks,). Defaults to ones.
            d_list (np.ndarray, optional): Bias terms for the second affine mapping. Expected shape: (num_blocks,).
                                           Defaults to zeros.
            delta2_list (np.ndarray, optional): Fixed R_z rotation angles for the second phase adjustment per block.
                                               Expected shape: (num_blocks,). Defaults to π/4 for each block.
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

        # Initialize fixed R_z rotation angles for the first phase adjustment δ_{l,1}
        if delta1_list is None:
            self.delta1_list = np.full(self.num_blocks, np.pi/4)
        else:
            if len(delta1_list) != self.num_blocks:
                raise ValueError(f"delta1_list must have length {self.num_blocks}.")
            self.delta1_list = np.array(delta1_list)

        # Initialize parameters for the second (residual) affine mapping g_l(x) = c_l*x + d_l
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

        # Initialize fixed R_z rotation angles for the second phase adjustment δ_{l,2}
        if delta2_list is None:
            self.delta2_list = np.full(self.num_blocks, np.pi/4)
        else:
            if len(delta2_list) != self.num_blocks:
                raise ValueError(f"delta2_list must have length {self.num_blocks}.")
            self.delta2_list = np.array(delta2_list)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.
        
        The circuit processes the 80-dimensional input in 8 blocks of 10 features each. For each block l:
          1. Each feature is normalized: norm(x) = (x - normalization_min) / (normalization_max - normalization_min).
          2. An R_y rotation is applied with angle f_l(x) = a_l * norm(x) + b_l.
          3. A fixed R_z rotation with angle δ_{l,1} is applied next.
          4. A shallow residual encoding is performed by applying an additional R_y rotation with angle
             g_l(x) = c_l * norm(x) + d_l.
          5. A second fixed R_z rotation with angle δ_{l,2} is applied.
          6. A parallel intra-block entanglement layer (a fixed CNOT ladder) is then executed on the 10 qubits.
        After processing all blocks sequentially on the same 10-qubit register, a final global entanglement
        layer (a cyclic CZ network) is applied.
        
        Optionally, an error mitigation layer using Identity gates can be appended.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # Process each block sequentially
        for block in range(self.num_blocks):
            # Process each of the 10 features in the current block
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                # Fixed min–max normalization
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                # First affine mapping: f_l(x) = a_l * norm_val + b_l
                angle_f = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle_f, wires=[qubit])
                # First conditional phase adjustment: fixed R_z rotation with angle δ_{l,1}
                qml.RZ(phi=self.delta1_list[block], wires=[qubit])
                # Second (residual) affine mapping: g_l(x) = c_l * norm_val + d_l
                angle_g = self.c_list[block] * norm_val + self.d_list[block]
                qml.RY(phi=angle_g, wires=[qubit])
                # Second conditional phase adjustment: fixed R_z rotation with angle δ_{l,2}
                qml.RZ(phi=self.delta2_list[block], wires=[qubit])
            
            # Intra-block entanglement: apply a fixed CNOT ladder in parallel across the 10 qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Global entanglement: apply a cyclic CZ layer across all 10 qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # Optional Error Mitigation Layer: apply Identity gates on all qubits if enabled
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
