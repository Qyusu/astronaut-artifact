import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class HierarchicalResidualIntegrationWithEmbeddedInterBlockPhaseAdjustmentsFeatureMap(BaseFeatureMap):
    """
    Hierarchical Residual Integration with Embedded Inter-Block Phase Adjustments feature map.

    This feature map restructures an 80-dimensional input into eight blocks (each containing 10 features),
    which are hierarchically organized into two modules (Module A: blocks 1–4; Module B: blocks 5–8) based
    on offline clustering of feature correlations. In each block, fixed min–max normalization is applied,
    and the features are linearly mapped via a block-specific affine function

         f_l(x) = a_l * x + b_l

    to determine the angles for R_y rotations. A fixed intra-block entanglement layer (a CNOT ladder) is
    then applied to ensure robust local interactions. Subsequently, a conservative cyclic CZ network
    (E_modular^(CZ)) interconnects blocks within each module, with a single bridging CZ gate between the
    modules to capture global correlations.

    After the modular entanglement stage, a global cyclic CZ layer (E_global) fuses the collective state.
    An intermittent fixed R_z rotation with a uniform angle γ is then applied to counteract phase
    drifts. Finally, a shallow residual encoding layer is performed on each block using a secondary affine
    mapping

         g_l(x) = c_l * x + d_l

    via additional R_y rotations, consolidating residual correlations. The entire circuit is
    non-trainable, relies solely on fixed, offline-calibrated parameters, and is designed for a 10-qubit
    simulator.

    Overall, the circuit is constructed as follows:

      Φ(x) = E_final · [ ∏ (over modules m=1,2 and blocks l in M_m) { E_intra^(l) · (⊗_{j=1}^{10} R_y(f_l(x_{10(l-1)+j})) ) }
               · E_modular^(CZ) · (⊗_{j=1}^{10} R_z(γ)) · [ ∏_{l=1}^{8} (⊗_{j=1}^{10} R_y(g_l(x_{10(l-1)+j})) ) ] ] |0⟩^(⊗10)

    where E_intra^(l) is the fixed intra-block CNOT ladder, E_modular^(CZ) applies cyclic CZ gates within
    each module (with a bridging CZ between modules), and E_final is the final global cyclic CZ layer.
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
        Initialize the Hierarchical Residual Integration with Embedded Inter-Block Phase Adjustments feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the 80-dimensional input. Must satisfy
                                        n_qubits * num_blocks = 80. Default is 8.
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Scale factors for the first affine mapping f_l(x) = a_l*x + b_l for each block.
                                           Expected shape: (num_blocks,). Defaults to ones.
            b_list (np.ndarray, optional): Bias terms for the first affine mapping. Expected shape: (num_blocks,).
                                           Defaults to zeros.
            c_list (np.ndarray, optional): Scale factors for the second (residual) affine mapping g_l(x) = c_l*x + d_l.
                                           Expected shape: (num_blocks,). Defaults to ones.
            d_list (np.ndarray, optional): Bias terms for the second affine mapping. Expected shape: (num_blocks,).
                                           Defaults to zeros.
            gamma (float, optional): Fixed R_z rotation angle applied uniformly after modular entanglement. Default is π/4.
            apply_error_mitigation (bool, optional): If True, applies an Identity gate on each qubit for error mitigation.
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

        # Initialize affine parameters for the first encoding stage f_l(x) = a_l*x + b_l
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

        # Initialize affine parameters for the residual (second) encoding stage g_l(x) = c_l*x + d_l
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

        The circuit performs the following operations:
          1. For each block l (l = 0, …, 7):
             - Normalize each of the 10 features: norm(x) = (x - normalization_min) / (normalization_max - normalization_min).
             - Apply an R_y rotation with angle f_l(x) = a_l * norm(x) + b_l on each qubit (first encoding stage).
             - Apply a fixed intra-block entanglement layer via a CNOT ladder on the 10 qubits.
          2. Modular Entanglement Layer:
             - Partition the qubits into two modules: Module A (wires 0–4) and Module B (wires 5–9).
             - Within each module, apply a cyclic CZ layer connecting adjacent qubits, and close the cycle.
             - Apply a bridging CZ gate between the two modules (e.g., connecting qubit 4 and qubit 5).
          3. Global Entanglement Layer:
             - Apply a cyclic CZ layer across all 10 qubits.
          4. Intermittent R_z Adjustment:
             - Apply a fixed R_z rotation with angle γ uniformly to all qubits.
          5. Shallow Residual Encoding Stage:
             - For each block l (l = 0, …, 7), re-process the corresponding 10 features by applying an R_y rotation with angle
               g_l(x) = c_l * norm(x) + d_l (second encoding stage).
          6. Final Global Entanglement Layer:
             - Apply a final cyclic CZ layer across all qubits to consolidate the correlated state.
          7. Optional Error Mitigation:
             - If enabled, apply an Identity gate on each qubit.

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
            # Intra-block entanglement: fixed CNOT ladder
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Modular Entanglement Layer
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
        # Bridging CZ between modules (e.g., connect qubit 4 and qubit 5)
        qml.CZ(wires=[module_A[-1], module_B[0]])

        # Global Entanglement Layer
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i+1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Intermittent R_z Adjustment
        for qubit in range(self.n_qubits):
            qml.RZ(phi=self.gamma, wires=[qubit])

        # Shallow Residual Encoding Stage
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                angle_res = self.c_list[block] * norm_val + self.d_list[block]
                qml.RY(phi=angle_res, wires=[qubit])

        # Final Global Entanglement Layer
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i+1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Optional Error Mitigation
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
