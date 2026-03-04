import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridDataDrivenSelectiveOverlapMap(BaseFeatureMap):
    """
    Hybrid Data-Driven Selective Overlap Map feature map.

    This feature map processes an 80-dimensional input that is first reordered using a PCA-based permutation
    to cluster strongly correlated features. The reordered vector is partitioned into blocks, each block comprising
    two encoding layers. In each block, every qubit encodes two features via sequential R_z and R_y rotations with angles
    scaled by 2π. In the first (local) layer of each block, a standard non-overlapping encoding is used. In the second
    (global) layer the encoding is adjusted based on the block-specific variance σ_b: if σ_b exceeds an adaptive threshold
    τ_d (e.g. set to the 75th percentile of block variances if not provided), the encoding adopts a one-feature overlap
    (i.e. the feature index function is shifted), and an extra global entanglement layer is applied.

    The operations per block (b) are as follows:
      1. Compute block base index: base = b * (4 * n_qubits) where n_qubits is the number of qubits;
         each block (in the non-overlapping case) uses 4*n_qubits features.
      2. Layer 1 (local encoding): For each qubit q (0-indexed), use indices:
             idx_rz = base + 2*q
             idx_ry = base + 2*q + 1
         Then apply a local ring entanglement (cyclic CNOT pattern).
      3. Layer 2 (global encoding):
         - If the block variance σ_b ≤ τ_d, use non-overlapping encoding with offset = 2*n_qubits, i.e.,
             idx_rz = base + 2*n_qubits + 2*q
             idx_ry = base + 2*n_qubits + 2*q + 1
         - If σ_b > τ_d, use overlapping encoding with offset = 2*n_qubits - 1, i.e.,
             idx_rz = base + (2*n_qubits - 1) + 2*q
             idx_ry = base + (2*n_qubits - 1) + 2*q + 1
         Then apply a global entanglement layer (fully-connected CNOT network).
         Additionally, if σ_b > τ_d, an extra global entanglement layer is applied to further enhance long-range correlations.

    The overall circuit is the product over all blocks.
    """

    def __init__(self, n_qubits: int = 10, tau: float = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Hybrid Data-Driven Selective Overlap Map feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            tau (float, optional): Adaptive threshold for high block variance. If None, it will be computed from the
                                     input block variances using the 75th percentile.
            permutation (np.ndarray, optional): A permutation array of length 80 that reorders the input features
                                                  based on PCA. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # In this design, each block is assumed to consist of two layers, consuming 4*n_qubits features in the
        # non-overlapping case. For n_qubits=10, each block uses 40 features.
        self.block_size: int = 4 * n_qubits
        self.blocks: int = int(np.floor(80 / self.block_size))
        
        # Store the adaptive threshold tau; if not provided, it will be computed dynamically during feature_map
        self.tau: float = tau
        
        # Set the static PCA-based permutation; default to identity if not provided
        if permutation is None:
            self.permutation: np.ndarray = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Data-Driven Selective Overlap Map feature map.

        The 80-dimensional input vector x is first reordered using the stored permutation. It is then partitioned into
        blocks of size 4*n_qubits. For each block b, the variance σ_b is computed. A dynamic threshold τ_d is determined
        as the 75th percentile of all block variances (if self.tau is not provided). Each block is then processed as follows:
          - Layer 1 (local encoding): Each qubit q is encoded using features at indices base + 2*q and base + 2*q + 1.
            A local ring entanglement (cyclic CNOTs) is applied.
          - Layer 2 (global encoding):
              If σ_b ≤ τ_d, a non-overlapping encoding is used with offset = 2*n_qubits.
              If σ_b > τ_d, an overlapping encoding is used with offset = 2*n_qubits - 1, and an extra global entanglement
              layer is applied after the standard global entanglement.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        # Reorder input features via the static PCA-derived permutation
        x_reordered: np.ndarray = x[self.permutation]

        # First, compute variances for each block
        block_variances = []
        for b in range(self.blocks):
            base = b * self.block_size
            block = x_reordered[base: base + self.block_size]
            if len(block) < self.block_size:
                block = np.pad(block, (0, self.block_size - len(block)), constant_values=0.0)
            sigma_b = np.var(block)
            block_variances.append(sigma_b)

        # Determine dynamic threshold τ_d
        if self.tau is None and len(block_variances) > 0:
            tau_d = np.percentile(block_variances, 75)
        else:
            tau_d = self.tau if self.tau is not None else 0.0

        # Process each block
        for b in range(self.blocks):
            base = b * self.block_size
            sigma_b = block_variances[b]
            
            # --- Layer 1: Local Encoding and Ring Entanglement ---
            # For layer 1, use non-overlapping encoding: indices = base + 2*q and base + 2*q + 1 for q=0,...,n_qubits-1
            for q in range(self.n_qubits):
                idx_rz = base + 2 * q
                idx_ry = base + 2 * q + 1
                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q])
                qml.RY(phi=angle_ry, wires=[q])
            
            # Apply local ring entanglement (cyclic CNOTs)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # --- Layer 2: Global Encoding and Global Entanglement ---
            # Determine offset for encoding based on block variance
            if sigma_b <= tau_d:
                offset = 2 * self.n_qubits  # non-overlapping encoding
            else:
                offset = 2 * self.n_qubits - 1  # one-feature overlap
            
            # For layer 2, encode each qubit using indices starting at base + offset
            for q in range(self.n_qubits):
                idx_rz = base + offset + 2 * q
                idx_ry = base + offset + 2 * q + 1
                angle_rz = 2 * np.pi * (x_reordered[idx_rz] if idx_rz < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_ry] if idx_ry < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q])
                qml.RY(phi=angle_ry, wires=[q])
            
            # Apply global entanglement: fully-connected CNOT network
            for control in range(self.n_qubits):
                for target in range(control + 1, self.n_qubits):
                    qml.CNOT(wires=[control, target])
            
            # If block variance is high, apply an extra global entanglement layer
            if sigma_b > tau_d:
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
