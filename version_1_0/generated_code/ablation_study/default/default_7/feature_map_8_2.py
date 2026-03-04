import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class HierarchicalClusteredBlockEncodingWithIntermittentRzAdjustmentsFeatureMap(BaseFeatureMap):
    """
    Hierarchical Clustered Block Encoding with Intermittent R_z Adjustments feature map.

    This feature map reorganizes an 80-dimensional input into eight blocks of 10 features, which are further
    grouped into two modules (Module A: blocks 1–4 and Module B: blocks 5–8) based on offline clustering
    of feature correlations. In each block, fixed min–max normalization is applied and the features are mapped
    to R_y rotation angles via a block-specific affine function:

        f_l(x) = a_l * x + b_l

    (with a_l and b_l calibrated offline). A fixed intra-block entanglement layer (a CNOT ladder) is then
    applied to capture local correlations. Next, a modular entanglement layer interconnects blocks within each
    module using a cyclic pattern of CZ gates and includes a single bridging CZ gate between the two modules
    to secure global coherence.

    After the modular entanglement layer, a global cyclic CZ layer (E_global) fuses the entire register, and
    an intermittent fixed R_z rotation with a uniform angle γ is applied to all qubits to optimize phase
    alignment. Finally, a shallow extra (residual) encoding layer is applied, wherein each block is re-encoded
    via an additional R_y rotation based on a secondary affine mapping

        g_l(x) = c_l * x + d_l

    The overall circuit is given by:

      Φ(x) = [ ∏_{l=1}^{8} (E_intra^(l) · (⊗_{j=1}^{10} R_y(f_l(x_{10(l-1)+j}))) ) ]
             · E_modular^(CZ) · E_global · (⊗_{j=1}^{10} R_z(γ)) · [ ∏_{l=1}^{8} (⊗_{j=1}^{10} R_y(g_l(x_{10(l-1)+j}))) ] |0⟩^(⊗10)

    Here, E_intra^(l) denotes the fixed intra-block CNOT ladder, E_modular^(CZ) applies cyclic CZ gates within
    each module along with a bridging CZ between modules, and E_global is a cyclic global CZ layer. All fixed
    parameters (a_l, b_l, c_l, d_l, and γ) are determined offline.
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
                 gamma: float = np.pi/4,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Hierarchical Clustered Block Encoding with Intermittent R_z Adjustments feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the input (n_qubits * num_blocks must equal 80).
                                          Default is 8.
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Array of scale factors for the first affine mapping f_l(x)=a_l*x+b_l, for each block.
                                           Expected shape: (num_blocks,). Defaults to ones.
            b_list (np.ndarray, optional): Array of bias terms for the first affine mapping. Expected shape: (num_blocks,).
                                           Defaults to zeros.
            c_list (np.ndarray, optional): Array of scale factors for the second (residual) affine mapping g_l(x)=c_l*x+d_l,
                                           for each block. Expected shape: (num_blocks,). Defaults to ones.
            d_list (np.ndarray, optional): Array of bias terms for the second affine mapping. Expected shape: (num_blocks,).
                                           Defaults to zeros.
            gamma (float, optional): Fixed R_z rotation angle applied uniformly after global entanglement.
                                       Default is π/4.
            apply_error_mitigation (bool, optional): If True, applies an error mitigation layer using Identity gates.
                                                     Default is False.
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

        # Initialize first-stage affine parameters f_l(x) = a_l*x + b_l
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

        # Initialize second-stage (residual) affine parameters g_l(x) = c_l*x + d_l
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
        Create the quantum circuit for the Hierarchical Clustered Block Encoding with Intermittent R_z Adjustments feature map.

        The circuit executes the following steps:
          1. First Encoding Stage:
             For each block (l = 0, ..., 7):
               - Normalize each of the 10 features: norm(x) = (x - normalization_min) / (normalization_max - normalization_min).
               - Apply an R_y rotation using f_l(x) = a_l * norm(x) + b_l on each qubit.
               - Apply a fixed intra-block entanglement layer (a CNOT ladder) on the 10 qubits.
          2. Modular Entanglement Layer (E_modular^(CZ)):
             - Define Module A with qubits 0–4 and Module B with qubits 5–9.
             - For each module, apply cyclic CZ gates (e.g., connect 0-1, 1-2, 2-3, 3-4, and close the cycle).
             - Apply a bridging CZ gate between the modules (e.g., connecting qubit 4 and qubit 5).
          3. Global Entanglement Layer (E_global):
             - Apply a cyclic CZ layer across all qubits.
          4. Intermittent R_z Adjustment:
             - Apply a uniform R_z rotation with angle γ on all qubits.
          5. Shallow Residual Encoding Stage (E_shallow):
             For each block (l = 0, ..., 7):
               - Normalize the corresponding 10 features and compute the residual angle using g_l(x) = c_l * norm(x) + d_l.
               - Apply an R_y rotation with the computed angle on each qubit.
          6. (Optional) Error Mitigation:
             - If enabled, apply an Identity gate on each qubit.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # First Encoding Stage: Process each of the 8 blocks sequentially
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                angle = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle, wires=[qubit])
            # Intra-block entanglement: apply a fixed CNOT ladder
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Modular Entanglement Layer: interconnect blocks within modules
        # Define modules: Module A (qubits 0-4), Module B (qubits 5-9)
        module_A = list(range(0, self.n_qubits // 2))
        module_B = list(range(self.n_qubits // 2, self.n_qubits))
        # Apply cyclic CZ in Module A
        for i in range(len(module_A) - 1):
            qml.CZ(wires=[module_A[i], module_A[i + 1]])
        qml.CZ(wires=[module_A[-1], module_A[0]])
        # Apply cyclic CZ in Module B
        for i in range(len(module_B) - 1):
            qml.CZ(wires=[module_B[i], module_B[i + 1]])
        qml.CZ(wires=[module_B[-1], module_B[0]])
        # Apply bridging CZ between modules (e.g., connect qubit 4 and qubit 5)
        qml.CZ(wires=[module_A[-1], module_B[0]])

        # Global Entanglement Layer: Apply a cyclic CZ layer over all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Intermittent R_z Adjustment: Apply a uniform R_z rotation with angle gamma on all qubits
        for qubit in range(self.n_qubits):
            qml.RZ(phi=self.gamma, wires=[qubit])

        # Shallow Residual Encoding Stage: Process each block again
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                angle_res = self.c_list[block] * norm_val + self.d_list[block]
                qml.RY(phi=angle_res, wires=[qubit])

        # Optional Error Mitigation Layer
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
