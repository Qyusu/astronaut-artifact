import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List, Tuple


class ModularInterBlockConnectivityWithOptimizedStatisticalCalibrationFeatureMap(BaseFeatureMap):
    """
    Modular Inter-Block Connectivity with Optimized Statistical Calibration feature map.

    This feature map decomposes an 80-dimensional input into eight blocks (each of 10 features) and groups them
    into two modules (Module A: blocks 1–4; Module B: blocks 5–8). For each block l (l = 1,...,8), the features
    are normalized using fixed min–max scaling and then mapped to rotation angles via a block-specific affine
    transformation:

        f_l(x) = a_l * x + b_l

    where the affine parameters a_l and b_l are calibrated offline using statistical metrics (e.g., skewness,
    kurtosis, covariance, and mutual information). Within each block, R_y rotations are applied on the 10 qubits,
    followed by a shallow intra-block entanglement layer (implemented as a CNOT ladder) to capture local correlations.

    Next, a modular entanglement layer employs fixed CZ gates in a cyclic pattern to connect blocks within the same
    module and to introduce selective cross-module bridges (e.g., connecting block 2 with block 6 and block 4 with
    block 8). Following this, a second encoding stage uses a fixed, non‐trainable linear projection via a predetermined
    10×80 matrix F (for example, DFT-inspired) to compute new R_y rotation angles for each qubit:

        angle_j = 2π * (Σ_{i=1}^{80} F_{ji} * x_i)

    Finally, a shallow cyclic entanglement layer using CZ gates consolidates all feature interactions, yielding
    an expressive kernel for QSVM classification on NISQ devices.

    Overall, the circuit implemented is:

      Φ(x) = E_final { (∏ₗ₌₁⁸ [E_CNOT^(l) · (⊗ⱼ₌₁¹⁰ R_y(f_l(x₍₁₀(l−1)+j₎))]) ) ·
               E_modular^(CZ) · (⊗ⱼ₌₁¹⁰ R_y(2π Σᵢ₌₁⁸⁰ F_{ji} x_i)) }
               |0⟩^(⊗10)

    where f_l(x)= a_l*x + b_l, and all parameters (a_l, b_l, F, and the CZ connectivity) are fixed
    and determined offline.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 num_blocks: int = 8,
                 normalization_min: float = 0.0,
                 normalization_max: float = 1.0,
                 a_list: Optional[np.ndarray] = None,
                 b_list: Optional[np.ndarray] = None,
                 global_projection_matrix: Optional[np.ndarray] = None,
                 modular_cz_pairs: Optional[List[Tuple[int, int]]] = None,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Modular Inter-Block Connectivity with Optimized Statistical Calibration feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the input (n_qubits * num_blocks must equal 80).
                                           Default is 8.
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Array of scale factors for the affine mapping fₗ(x)=aₗ*x+bₗ.
                                           Expected shape: (num_blocks,). Defaults to ones.
            b_list (np.ndarray, optional): Array of bias terms for the affine mapping fₗ(x)=aₗ*x+bₗ.
                                           Expected shape: (num_blocks,). Defaults to zeros.
            global_projection_matrix (np.ndarray, optional): A fixed 10×80 projection matrix F for the second encoding stage.
                                           If None, a DFT-inspired real-valued matrix is generated.
            modular_cz_pairs (List[Tuple[int, int]], optional): List of qubit pairs for the modular entanglement layer.
                                           If None, a default pattern is used.
            apply_error_mitigation (bool, optional): Whether to apply an optional error mitigation layer. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_blocks = num_blocks
        self.norm_min = normalization_min
        self.norm_max = normalization_max
        self.apply_error_mitigation = apply_error_mitigation

        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits * self.num_blocks}.")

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

        # Initialize the global projection matrix F of shape (n_qubits, 80)
        expected_shape = (self.n_qubits, 80)
        if global_projection_matrix is None:
            # Generate a DFT-inspired real-valued projection matrix
            F = np.zeros((self.n_qubits, 80))
            for j in range(self.n_qubits):
                for i in range(80):
                    F[j, i] = np.cos(2 * np.pi * j * i / 80)
            self.global_projection_matrix = F
        else:
            if global_projection_matrix.shape != expected_shape:
                raise ValueError(f"global_projection_matrix must have shape {expected_shape}, got {global_projection_matrix.shape}.")
            self.global_projection_matrix = global_projection_matrix

        # Set default modular CZ pairs if not provided
        # For example, a pattern that connects qubits to emulate intra-module and selective cross-module bridges
        if modular_cz_pairs is None:
            self.modular_cz_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9), (1, 6), (3, 8)]
        else:
            self.modular_cz_pairs = modular_cz_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Modular Inter-Block Connectivity with Optimized Statistical Calibration feature map.

        The circuit performs the following operations:
          1. First Encoding Stage (per block):
             - For each block (of 10 features), normalize each feature using fixed min–max scaling and
               compute the rotation angle using fₗ(x)=aₗ*x+bₗ.
             - Apply an R_y rotation with the computed angle on the corresponding qubit.
             - Apply an intra-block entanglement layer using a shallow CNOT ladder.
          2. Modular Entanglement Layer:
             - Apply fixed CZ gates based on a predetermined pattern to connect blocks within the same module
               and to form selective cross-module bridges.
          3. Second Encoding Stage (Global Projection):
             - For each qubit j, compute the angle:
                     angle_j = 2π * (Σ₍ᵢ₌₁₎⁸⁰ F[j,i] * x[i])
               and apply an R_y rotation with this angle.
          4. Final Global Entanglement:
             - Apply a cyclic CZ layer across all qubits.
          5. Optional Error Mitigation:
             - If enabled, apply an Identity gate on each qubit as a placeholder for error mitigation.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # First Encoding Stage: Process each block sequentially
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                idx = block * self.n_qubits + qubit
                norm_val = (x[idx] - self.norm_min) / (self.norm_max - self.norm_min)
                angle = self.a_list[block] * norm_val + self.b_list[block]
                qml.RY(phi=angle, wires=[qubit])
            # Intra-block entanglement: shallow CNOT ladder
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Modular Entanglement Layer: Apply fixed CZ gates based on the predetermined pattern
        for (q1, q2) in self.modular_cz_pairs:
            qml.CZ(wires=[q1, q2])
        
        # Second Encoding Stage: Global projection via a fixed linear transformation
        for qubit in range(self.n_qubits):
            angle_global = 2 * np.pi * np.dot(self.global_projection_matrix[qubit], x)
            qml.RY(phi=angle_global, wires=[qubit])
        
        # Final Global Entanglement: Apply a cyclic CZ layer across all qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # Optional Error Mitigation Layer
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
