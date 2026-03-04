import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List, Tuple


class InterleavedGlobalLocalEncodingWithExpandedInterBlockEntanglementFeatureMap(BaseFeatureMap):
    """
    Interleaved Global-Local Encoding with Expanded Inter-Block Entanglement feature map.

    This feature map implements a two-stage encoding process on a 10-qubit simulator using 80 input features.
    The process is as follows:

    1. Local (Block) Encoding:
       - The 80-dimensional input is partitioned into eight blocks (l = 1,...,8) of 10 features each.
       - Within each block, features are first normalized using fixed min–max scaling:
             norm(x) = (x - normalization_min) / (normalization_max - normalization_min)
       - A block-specific affine transformation is applied: fₗ(x) = aₗ * norm(x) + bₗ.
       - An R_y rotation with angle fₗ(x) is applied on each of the 10 qubits (wires 0,...,9).
       - A fixed intra-block entanglement layer is subsequently applied via a CNOT ladder to capture local correlations.

    2. Expanded Inter-Block Entanglement:
       - After processing all blocks sequentially, an expanded inter-block entanglement layer is applied.
       - This layer uses a predetermined set of Controlled‑Z (CZ) gates (specified by a list of qubit pairs) to
         establish not only consecutive but also additional global entangling connections.

    3. Global Second Encoding:
       - A fixed, non-trainable linear projection is then applied to the entire 10-qubit register.
       - A predetermined 10×80 projection matrix F (e.g., derived from a DFT-like construction) is used to
         compute new R_y rotation angles for each qubit as follows:
             angle_j = 2π * (Σᵢ₌₁⁸⁰ F₍ⱼᵢ₎ * xᵢ)
         for qubit j (j = 0,...,9).

    4. Final Global Entanglement:
       - A cyclic entanglement layer, implemented via CZ gates in a cycle, is applied to consolidate the encoding.

    The overall circuit is given by:

      Φ(x) = E_final · [ (∏ₗ₌₁⁸ (E_intra^(l) · ⊗ⱼ₌₁¹⁰ R_y(aₗ * norm(x₍₁₀(l−1)+j₎) + bₗ)) ) ·
              E_CZ^(expanded) · (⊗ⱼ₌₁¹⁰ R_y(2π Σᵢ₌₁⁸⁰ F₍ⱼᵢ₎ * xᵢ)) ] |0⟩^(⊗10)

    All parameters (aₗ, bₗ for block-specific affine transformations and F for global encoding) are fixed
    (non-trainable) and can be provided or are generated with default choices.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 num_blocks: int = 8,
                 normalization_min: float = 0.0,
                 normalization_max: float = 1.0,
                 a_list: Optional[np.ndarray] = None,
                 b_list: Optional[np.ndarray] = None,
                 global_projection_matrix: Optional[np.ndarray] = None,
                 expanded_cz_pairs: Optional[List[Tuple[int, int]]] = None,
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Interleaved Global-Local Encoding with Expanded Inter-Block Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the 80-dimensional input. Default is 8.
                                        (n_qubits * num_blocks must equal 80.)
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            a_list (np.ndarray, optional): Array of scale factors for the block-specific affine transformation
                                           fₗ(x) = aₗ*x + bₗ. Expected shape: (num_blocks,). Defaults to ones.
            b_list (np.ndarray, optional): Array of bias terms for the block-specific affine transformation.
                                           Expected shape: (num_blocks,). Defaults to zeros.
            global_projection_matrix (np.ndarray, optional): A fixed 10×80 projection matrix F for global encoding.
                                           If None, a DFT-inspired real-valued matrix is generated.
            expanded_cz_pairs (List[Tuple[int, int]], optional): List of qubit pairs for the expanded inter-block
                                           entanglement layer. If None, a default pattern is used.
            apply_error_mitigation (bool, optional): Whether to apply an optional error mitigation layer.
                                                     Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_blocks = num_blocks
        self.normalization_min = normalization_min
        self.normalization_max = normalization_max
        self.apply_error_mitigation = apply_error_mitigation

        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

        # Initialize block-specific affine parameters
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

        # Initialize the global projection matrix (F) for the second encoding round
        expected_shape = (self.n_qubits, 80)
        if global_projection_matrix is None:
            # Generate a DFT-inspired real-valued projection matrix
            F = np.zeros((self.n_qubits, 80))
            for j in range(self.n_qubits):
                for i in range(80):
                    # Use cosine as the real part of the DFT basis
                    F[j, i] = np.cos(2 * np.pi * j * i / 80)
            self.global_projection_matrix = F
        else:
            if global_projection_matrix.shape != expected_shape:
                raise ValueError(f"global_projection_matrix must have shape {expected_shape}, got {global_projection_matrix.shape}")
            self.global_projection_matrix = global_projection_matrix

        # Set default expanded CZ pairs if not provided
        if expanded_cz_pairs is None:
            # Default pattern: connect qubit 0 with 5, 1 with 6, 2 with 7, 3 with 8, and 4 with 9
            self.expanded_cz_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.expanded_cz_pairs = expanded_cz_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Interleaved Global-Local Encoding with Expanded Inter-Block Entanglement feature map.

        The circuit performs the following steps:
          1. For each block (of 10 features):
             - Normalize each feature using fixed min–max scaling.
             - Apply an R_y rotation on each qubit with angle fₗ(x) = aₗ * norm(x) + bₗ.
             - Apply an intra-block entanglement layer (CNOT ladder) across adjacent qubits.
          2. Apply an expanded inter-block entanglement layer via fixed CZ gates (using a preset connection pattern).
          3. Globally encode the input by applying R_y rotations on each qubit with angles computed as
             2π * (Σ₍ᵢ₌₁₎⁸⁰ F₍ⱼᵢ₎ * xᵢ) for qubit j.
          4. Apply a final cyclic entanglement layer using CZ gates across all qubits.
          5. Optionally, apply an error mitigation layer.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # Step 1: Block-local encoding
        for block in range(self.num_blocks):
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit
                # Normalize the feature
                normalized_value = (x[feature_index] - self.normalization_min) / (self.normalization_max - self.normalization_min)
                # Compute the rotation angle using the block-specific affine transformation
                angle = self.a_list[block] * normalized_value + self.b_list[block]
                qml.RY(phi=angle, wires=[qubit])
            
            # Apply intra-block entanglement: CNOT ladder across adjacent qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
        # Step 2: Expanded inter-block entanglement using fixed CZ gates
        for (q1, q2) in self.expanded_cz_pairs:
            qml.CZ(wires=[q1, q2])
        
        # Step 3: Global second encoding using the fixed projection matrix
        for qubit in range(self.n_qubits):
            # Compute the weighted sum for qubit j
            angle_global = 2 * np.pi * np.dot(self.global_projection_matrix[qubit], x)
            qml.RY(phi=angle_global, wires=[qubit])
        
        # Step 4: Final global entanglement: cyclic CZ layer
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # Step 5: Optional error mitigation layer (placeholder using Identity operations)
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                qml.Identity(wires=[qubit])
