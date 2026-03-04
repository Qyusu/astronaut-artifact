import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class ConservativeModularBlockEncodingWithSimplifiedInterBlockEntanglementFeatureMap(BaseFeatureMap):
    """
    Conservative Modular Block Encoding with Simplified Inter-Block Entanglement feature map.

    This feature map segments an 80-dimensional input into eight blocks (each with 10 features), which are
    organized into two modules (Module A: blocks 1–4; Module B: blocks 5–8). In each block,
    features are first normalized using fixed min–max scaling and then mapped to rotation angles via a
    block-specific affine function:

        fₗ(x) = aₗ * x + bₗ

    This mapping is calibrated offline to ensure the rotation angles lie within an optimal operational
    interval. An R_y rotation is then applied on each qubit for the block, followed by a fixed intra-block
    entanglement layer implemented as a CNOT ladder (E_intra^(l)).

    After processing all blocks, a modular entanglement layer (E_modular^(CZ)) is applied. This layer
    employs a cyclic CZ pattern within each module and introduces a single bridging CZ between Module A and
    Module B (e.g., connecting block 4 to block 5) to promote critical global correlations without
    over-entanglement.

    Finally, a final global entanglement layer (E_final) is applied in a cyclic (ring) topology to consolidate
    the encoded state. An optional fixed linear projection stage (analogous to quantum pointwise convolution)
    can also be added, but here the design is kept conservative by using only non-trainable parameters and linear
    functions.

    The overall circuit implemented is:

      Φ(x) = E_final { ∏ₗ₌₁⁸ [E_intra^(l) · (⊗ⱼ₌₁¹⁰ R_y(fₗ(x_[10(l-1)+j])))] · E_modular^(CZ) } |0⟩^(⊗10)

    where E_intra^(l) is a fixed CNOT ladder for block l, and
          E_modular^(CZ) applies cyclic CZ gates within modules and a bridging CZ between modules.
    """
    def __init__(self,
                 n_qubits: int = 10,
                 num_blocks: int = 8,
                 normalization_min: float = 0.0,
                 normalization_max: float = 1.0,
                 a_list: Optional[np.ndarray] = None,
                 b_list: Optional[np.ndarray] = None,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Conservative Modular Block Encoding with Simplified Inter-Block Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks; must satisfy n_qubits * num_blocks = 80. Default is 8.
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Scale factors for the affine mappings fₗ(x)=aₗ*x+bₗ for each block.
                                           Expected shape: (num_blocks,). Defaults to an array of ones.
            b_list (np.ndarray, optional): Bias terms for the affine mappings fₗ(x)=aₗ*x+bₗ for each block.
                                           Expected shape: (num_blocks,). Defaults to an array of zeros.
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

        # Initialize affine parameters for block encoding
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

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Conservative Modular Block Encoding with Simplified Inter-Block Entanglement feature map.
        
        The circuit operates as follows:
          1. For each block l (l = 1,...,8):
             - Normalize each of the 10 features using fixed min–max scaling.
             - Compute the rotation angle using the affine mapping fₗ(x) = aₗ * norm(x) + bₗ,
               where norm(x) = (x - normalization_min) / (normalization_max - normalization_min).
             - Apply an R_y rotation with the computed angle on each qubit.
             - Apply an intra-block entanglement layer using a fixed CNOT ladder across the 10 qubits.
          2. Modular Entanglement Layer (E_modular^(CZ)):
             - Partition the qubits into two modules:
                   Module A: qubits 0 to 4
                   Module B: qubits 5 to 9
             - For each module, apply cyclic CZ gates to link the qubits in a ring:
                   For Module A: apply CZ between qubits 0-1, 1-2, 2-3, 3-4, and 4-0.
                   For Module B: apply CZ between qubits 5-6, 6-7, 7-8, 8-9, and 9-5.
             - Additionally, apply a bridging CZ gate between qubit 4 and qubit 5 to connect the modules.
          3. Final Global Entanglement (E_final):
             - Apply a cyclic CZ layer across all qubits by connecting qubits 0-1, 1-2, ..., 8-9, and 9-0.
          4. Optional Error Mitigation:
             - If enabled, apply an Identity gate on each qubit as a placeholder for error mitigation.
        
        Args:
            x (np.ndarray): An 80-dimensional input vector (each feature typically in [0, 1]).
        """
        # First Encoding Stage: Process each of the 8 blocks sequentially
        for block in range(self.num_blocks):
            # Process the current block's 10 features
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit
                norm_val = (x[feature_index] - self.norm_min) / (self.norm_max - self.norm_min)
                angle = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle, wires=[qubit])
            
            # Intra-block entanglement: Apply a fixed CNOT ladder on all 10 qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Modular Entanglement Layer (E_modular^(CZ)):
        # Define modules (Module A: qubits 0-4, Module B: qubits 5-9)
        module_A = list(range(0, self.n_qubits // 2))
        module_B = list(range(self.n_qubits // 2, self.n_qubits))

        # Apply cyclic CZ gates within Module A
        for i in range(len(module_A) - 1):
            qml.CZ(wires=[module_A[i], module_A[i+1]])
        qml.CZ(wires=[module_A[-1], module_A[0]])

        # Apply cyclic CZ gates within Module B
        for i in range(len(module_B) - 1):
            qml.CZ(wires=[module_B[i], module_B[i+1]])
        qml.CZ(wires=[module_B[-1], module_B[0]])

        # Apply bridging CZ between modules (e.g., connect qubit 4 and qubit 5)
        qml.CZ(wires=[self.n_qubits // 2 - 1, self.n_qubits // 2])

        # Final Global Entanglement (E_final): Apply a cyclic CZ layer over all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Optional Error Mitigation Layer
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
