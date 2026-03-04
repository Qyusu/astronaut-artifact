import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class EmbeddedInterBlockPhaseCorrectionWithPreGlobalResidualConsolidationFeatureMap(BaseFeatureMap):
    """
    Embedded Inter-Block Phase Correction with Pre-Global Residual Consolidation feature map.

    This feature map reorganizes an 80-dimensional input into eight blocks (each containing 10 features), which are
    hierarchically grouped into two modules (Module A: blocks 1–4; Module B: blocks 5–8) using offline clustering
    enhanced by mutual information. For each block l, fixed min–max normalization is applied and the features are
    encoded via a block-specific affine function

         f_l(x) = a_l * x + b_l

    to determine the R_y rotation angles. Immediately afterward, a fixed R_z rotation with phase δ_l is applied
    to correct phase misalignments. Robust intra-block entanglement is then induced by applying a fixed CNOT
    ladder across the 10 qubits (representing the block). 

    Next, a modular entanglement layer is applied: within each module a cyclic (ring) CZ network is executed and a single
    bridging CZ gate connects the two modules. Embedded within this inter-block entanglement is an additional
    fixed R_z rotation with uniform phase γ to mitigate phase dispersion.

    Finally, a shallow residual encoding layer consolidates any remaining correlations by applying additional
    R_y rotations using a secondary affine mapping

         g_l(x) = c_l * x + d_l

    across each block (denoted as E_shallow2). The overall operation of the circuit is given by:

      Φ(x) = E_shallow · [ ∏_{m=1}^{2} ∏_{l in M_m} ( E_{CNOT}^{(l)} · (⊗_{j=1}^{10} ( R_z(δ_l) R_y(f_l(x_{10(l-1)+j}) ) ) ) )
              · E_{CZ}^{(modular)} · (⊗_{j=1}^{10} R_z(γ) ) ] · E_shallow2 |0⟩^(⊗10)

    where E_shallow is an optional pre-global residual consolidation layer (set to identity by default), and
    E_shallow2 = ∏_{l=1}^{8} ⊗_{j=1}^{10} R_y( g_l(x_{10(l-1)+j}) ). All parameters (a_l, b_l, c_l, d_l, δ_l, and γ)
    are non-trainable and calibrated offline.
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
                 gamma: float = np.pi/4,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Embedded Inter-Block Phase Correction with Pre-Global Residual Consolidation feature map.

        Args:
            n_qubits (int, optional): Number of qubits; default is 10.
            num_blocks (int, optional): Number of blocks; must satisfy n_qubits * num_blocks = 80; default is 8.
            normalization_min (float, optional): Minimum value for fixed min–max normalization; default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization; default is 1.0.
            a_list (np.ndarray, optional): Scale factors for the first affine mapping f_l(x) = a_l*x + b_l.
                                           Expected shape: (num_blocks,). Defaults to an array of ones.
            b_list (np.ndarray, optional): Bias terms for the first affine mapping; expected shape: (num_blocks,).
                                           Defaults to an array of zeros.
            delta_list (np.ndarray, optional): Fixed R_z rotation phases δ_l for each block; expected shape: (num_blocks,).
                                               Defaults to an array with value π/4 for each block.
            c_list (np.ndarray, optional): Scale factors for the second affine mapping g_l(x) = c_l*x + d_l;
                                           expected shape: (num_blocks,). Defaults to an array of ones.
            d_list (np.ndarray, optional): Bias terms for the second affine mapping; expected shape: (num_blocks,).
                                           Defaults to an array of zeros.
            gamma (float, optional): Uniform R_z rotation angle applied after modular entanglement; default is π/4.
            apply_error_mitigation (bool, optional): If True, an error mitigation layer (Identity gates) is applied; default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_blocks = num_blocks
        self.norm_min = normalization_min
        self.norm_max = normalization_max
        self.gamma = gamma
        self.apply_error_mitigation = apply_error_mitigation

        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

        # Initialize affine parameters for R_y rotations in first encoding stage: f_l(x) = a_l*x + b_l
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

        # Initialize fixed R_z rotation phases for initial phase correction in each block (δ_l)
        if delta_list is None:
            self.delta_list = np.full(self.num_blocks, np.pi/4)
        else:
            if len(delta_list) != self.num_blocks:
                raise ValueError(f"delta_list must have length {self.num_blocks}.")
            self.delta_list = np.array(delta_list)

        # Initialize affine parameters for the residual encoding stage: g_l(x) = c_l*x + d_l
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
        Construct the quantum circuit for the feature map.

        The circuit is composed of three main parts:
          1. Main Block Encoding:
             For each block (l = 0, ..., 7):
               - For each feature in the block (indexed by j), normalize the feature:
                     norm(x) = (x - normalization_min) / (normalization_max - normalization_min).
               - Apply an R_y rotation with angle f_l(x) = a_l * norm(x) + b_l.
               - Apply a fixed R_z rotation with angle δ_l for phase correction.
               - Apply a fixed intra-block entanglement layer (a CNOT ladder) across the 10 qubits.
          2. Modular Global Entanglement with Embedded Phase Correction:
             - Apply a modular CZ network that interconnects blocks within each module and bridges the two modules.
             - Then, apply a uniform R_z rotation with angle γ on all qubits.
          3. Shallow Residual Encoding:
             - For each block, apply an additional R_y rotation with angle g_l(x) = c_l * norm(x) + d_l
               (this is E_shallow2).

        E_shallow (the pre-global residual consolidation layer) is taken as identity in this implementation.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # ----- Part 1: Main Block Encoding -----
        # (E_shallow is assumed to be identity, so no operation is applied here.)
        for block in range(self.num_blocks):
            # For each block, process its 10 features
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                # Apply R_y rotation using the first affine mapping f_l(x)
                angle_f = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle_f, wires=[qubit])
                # Apply fixed R_z rotation for phase correction
                qml.RZ(phi=self.delta_list[block], wires=[qubit])
            # Apply fixed intra-block entanglement (CNOT ladder) on the 10 qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i+1])

        # ----- Part 2: Modular Global Entanglement with Embedded Phase Correction -----
        # Define modules: Module A (qubits 0-4) and Module B (qubits 5-9)
        module_A = list(range(0, self.n_qubits // 2))
        module_B = list(range(self.n_qubits // 2, self.n_qubits))

        # Apply cyclic CZ within Module A
        for i in range(len(module_A) - 1):
            qml.CZ(wires=[module_A[i], module_A[i+1]])
        qml.CZ(wires=[module_A[-1], module_A[0]])
        
        # Apply cyclic CZ within Module B
        for i in range(len(module_B) - 1):
            qml.CZ(wires=[module_B[i], module_B[i+1]])
        qml.CZ(wires=[module_B[-1], module_B[0]])
        
        # Apply a bridging CZ gate between modules (e.g., connect qubit 4 and qubit 5)
        qml.CZ(wires=[module_A[-1], module_B[0]])
        
        # Apply a global cyclic CZ layer over all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i+1])
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # Apply uniform R_z rotation with angle γ on all qubits
        for qubit in range(self.n_qubits):
            qml.RZ(phi=self.gamma, wires=[qubit])

        # ----- Part 3: Shallow Residual Encoding (E_shallow2) -----
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                # Apply R_y rotation using the second affine mapping g_l(x)
                angle_g = self.c_list[block] * norm_val + self.d_list[block]
                qml.RY(phi=angle_g, wires=[qubit])

        # ----- Optional Error Mitigation -----
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
