import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Local-Global Encoding with Star Topology Entanglement feature map

    This feature map implements the following procedure:
    1. The 80-dimensional PCA-reduced input is partitioned into blocks. With a 10-qubit system, the data is divided
       into 8 blocks of 10 features each. In general, the total_features must be divisible by n_qubits.
    2. Each feature x_i is assigned a scaling factor α_i = p_i / (Σ_j p_j), where p_i is the PCA explained variance.
       Within each block, for each qubit j, an R_y rotation is applied with angle γ·α_i·x_i (with γ typically 2π).
    3. An aggregated rotation is then applied for each block: a weighted sum of the block's features is computed
       as S_b = Σ_{j in block} α_{j} x_{j}, and an R_y rotation with angle γ·β_b·S_b is applied on a designated
       representative qubit (with β_b derived from the block's total normalized variance, i.e. β_b = Σ_{j in block} α_{j}).
    4. A local intra-block entanglement is induced by applying a fixed CNOT ladder across all qubits after
       processing each block, capturing fine-grained correlations.
    5. Finally, a global entanglement layer is applied via a star topology: a central hub qubit (qubit 0) is
       connected to each block's representative qubit via Controlled-Z (CZ) gates, enhancing global feature interaction.

    Args:
        n_qubits (int): Number of qubits in the circuit (expected to be 10 for a 10-qubit simulator).
        total_features (int): Dimensionality of the input data (default is 80). Must be divisible by n_qubits.
        explained_variances (np.ndarray, optional): Array of PCA explained variances of shape (total_features,).
            If not provided, a default linearly spaced array is used.
        gamma (float, optional): Scaling constant for rotations (typically set to 2π).
        beta (np.ndarray, optional): Array of block weight factors of shape (num_blocks,). If not provided, each
            β_b is computed as the sum of the normalized explained variances for the block.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, explained_variances: np.ndarray = None,
                 gamma: float = 2 * np.pi, beta: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        # Ensure that the total_features is divisible by the number of qubits
        if total_features % n_qubits != 0:
            raise ValueError(f"total_features ({total_features}) must be divisible by n_qubits ({n_qubits}).")

        # Determine the number of blocks. For a 10-qubit system and 80 features, there will be 8 blocks.
        self.block_count: int = total_features // n_qubits

        # Set explained_variances; if not provided, use a default linearly spaced array
        if explained_variances is None:
            self.explained_variances: np.ndarray = np.linspace(0.1, 1.0, num=total_features)
        else:
            if explained_variances.shape[0] != total_features:
                raise ValueError(f"explained_variances must have length {total_features}.")
            self.explained_variances: np.ndarray = explained_variances

        # Compute normalized scaling factors (alphas) for each feature: α_i = p_i / (∑_j p_j)
        total_variance: float = np.sum(self.explained_variances)
        self.alphas: np.ndarray = self.explained_variances / total_variance

        # Set the rotation scaling constant γ
        self.gamma: float = gamma

        # Set block-specific weight factors β_b. If not provided, compute β_b as the sum of alphas for the block
        if beta is None:
            self.beta: np.ndarray = np.zeros(self.block_count)
            for b in range(self.block_count):
                start: int = b * self.n_qubits
                end: int = (b + 1) * self.n_qubits
                self.beta[b] = np.sum(self.alphas[start:end])
        else:
            if beta.shape[0] != self.block_count:
                raise ValueError(f"beta must have shape ({self.block_count},) but got {beta.shape}.")
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the hybrid local-global encoding feature map with star topology entanglement.

        The circuit performs the following steps:
          1. Applies Hadamard gates to all qubits to initialize an equal superposition state.
          2. Divides the 80-dimensional input into blocks (each of size equal to n_qubits).
          3. For each block:
             a. Applies individual R_y rotations on each qubit using angles γ·α_i·x_i.
             b. Computes a block-aggregated weighted sum and applies an additional R_y rotation with angle γ·β_b·(sum).
             c. Applies a local CNOT ladder for intra-block entanglement.
          4. Applies a global entanglement layer via a star topology, connecting a central hub qubit to each block's
             representative qubit via CZ gates.

        Args:
            x (np.ndarray): Input data vector of shape (total_features,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, but got {len(x)}.")

        # Step 1: Initialize all qubits in equal superposition
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Process each block sequentially
        for b in range(self.block_count):
            block_start: int = b * self.n_qubits
            block_end: int = (b + 1) * self.n_qubits

            # Step 2a: Apply individual R_y rotations on each qubit for the current block
            for j in range(self.n_qubits):
                feature_index: int = block_start + j
                angle: float = self.gamma * self.alphas[feature_index] * x[feature_index]
                qml.RY(phi=angle, wires=[j])

            # Step 2b: Compute aggregated weighted sum for the block and apply additional R_y rotation
            block_alphas: np.ndarray = self.alphas[block_start:block_end]
            block_x: np.ndarray = x[block_start:block_end]
            weighted_sum: float = np.dot(block_alphas, block_x)
            aggregated_angle: float = self.gamma * self.beta[b] * weighted_sum
            # Designate a representative qubit for this block. For a 10-qubit system with 8 blocks, we use qubits 1 to 8.
            rep_qubit: int = b + 1 if (b + 1) < self.n_qubits else 0
            qml.RY(phi=aggregated_angle, wires=[rep_qubit])

            # Step 2c: Local intra-block entanglement with a fixed CNOT ladder across all qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

        # Step 3: Global entanglement via star topology
        # Designate qubit 0 as the central hub and connect it with each block's representative qubit
        hub: int = 0
        for b in range(self.block_count):
            rep_qubit: int = b + 1 if (b + 1) < self.n_qubits else 0
            if rep_qubit != hub:
                qml.CZ(wires=[hub, rep_qubit])
