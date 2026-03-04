import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Triple-Layer Entanglement and Rotation Feature Map.

    This feature map partitions an 80-dimensional input into 8 disjoint blocks (each with 10 features).
    For each block, the circuit applies a three-layer operation on a 10-qubit system:
      1. An initial RY rotation on each qubit using angles scaled by αₗ, a normalized measure of the block's variance.
      2. An intra‑block entanglement layer implemented as a CNOT ladder that couples the qubits locally.
      3. A second RY rotation on each qubit using angles scaled by βₗ, computed from both the normalized variance and
         median absolute deviation (MAD) of the block's features.

    After processing all blocks sequentially, a global entanglement layer using Controlled‑Z gates is applied
    (with fixed connectivity simulating thresholded spectral clustering), followed by a final lightweight global RY
    rotation with fixed angle γ to mix the entangled information.

    Scaling factors per block are computed as follows:
      αₗ = normalized(Var(xₗ))
      βₗ = (normalized(Var(xₗ)) + normalized(MAD(xₗ)))/2
    where normalization is performed across all blocks to ensure the rotation angles remain within a stable range.

    Although the design does not depend on the number of qubits, this implementation is intended for a
    10-qubit simulator.

    Args:
        n_qubits (int): Number of qubits. (Should be 10 for this feature map design.)
        gamma (float, optional): Final global RY rotation angle. Default is 0.2.
        block_size (int, optional): Size of each disjoint block from the 80-dimensional input. Default is 10.
    """
    def __init__(self, n_qubits: int, gamma: float = 0.2, block_size: int = 10) -> None:
        """Initialize the Triple-Layer Entanglement and Rotation Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            gamma (float, optional): Final global RY rotation angle.
            block_size (int, optional): Number of features per block (should be 10 for an 80-dimensional input divided into 8 blocks).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.gamma: float = gamma
        self.block_size: int = block_size
        self.input_dim: int = 80
        if self.input_dim % self.block_size != 0:
            raise ValueError(f"Input dimension {self.input_dim} is not divisible by block_size {self.block_size}.")
        self.num_blocks: int = self.input_dim // self.block_size
        if self.num_blocks != 8:
            print(f"Warning: Expected 8 blocks for an 80-dimensional input, got {self.num_blocks} blocks.")
        if self.n_qubits != 10:
            print(f"Warning: The Triple-Layer Entanglement and Rotation Feature Map is designed for a 10-qubit simulator, but got {self.n_qubits} qubits.")

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Triple-Layer Entanglement and Rotation Feature Map.
        
        This method partitions the input data into disjoint blocks and applies a triple-layer operation on each block:
          1. Initial RY rotations on all 10 qubits with angles = αₗ * xₗ,j, where αₗ is computed from the block's variance.
          2. An intra‑block entanglement layer implemented as a CNOT ladder over qubits [0,...,9].
          3. A second RY rotation on all qubits with angles = βₗ * xₗ,j, where βₗ is computed from both the block's
             variance and MAD.
        After processing all blocks sequentially, a global entanglement layer using CZ gates is applied, followed by
        a final lightweight global RY rotation with fixed angle γ on every qubit.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input feature vector x must have {self.input_dim} features.")
        
        # Compute raw statistics for each block
        raw_vars = []
        raw_mads = []
        for l in range(self.num_blocks):
            start = l * self.block_size
            block = x[start:start + self.block_size]
            block_var = np.var(block)
            block_median = np.median(block)
            block_mad = np.median(np.abs(block - block_median))
            raw_vars.append(block_var)
            raw_mads.append(block_mad)
        
        raw_vars = np.array(raw_vars)
        raw_mads = np.array(raw_mads)
        
        # Normalize the block variances and MADs across blocks
        max_var = np.max(raw_vars) if np.max(raw_vars) != 0 else 1.0
        norm_vars = raw_vars / max_var
        max_mad = np.max(raw_mads) if np.max(raw_mads) != 0 else 1.0
        norm_mads = raw_mads / max_mad
        
        # Compute scaling factors for each block
        # αₗ for the initial RY rotations (derived solely from variance)
        alphas = norm_vars
        # βₗ for the second RY rotations (combination of variance and MAD)
        betas = (norm_vars + norm_mads) / 2
        
        # Process each block sequentially
        for l in range(self.num_blocks):
            start = l * self.block_size
            block = x[start:start + self.block_size]
            # First layer: Apply RY rotations on all qubits using scaling factor αₗ
            for j in range(self.block_size):
                angle = alphas[l] * block[j]
                qml.RY(phi=angle, wires=[j])
            
            # Intra‑block entanglement: CNOT ladder across adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
            
            # Second layer: Apply RY rotations on all qubits using scaling factor βₗ
            for j in range(self.block_size):
                angle = betas[l] * block[j]
                qml.RY(phi=angle, wires=[j])
        
        # Global entanglement layer using Controlled‑Z gates
        # Fixed connectivity pattern to simulate inter‑block (non-local) correlations
        cz_pairs = [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
        for pair in cz_pairs:
            qml.CZ(wires=pair)
        
        # Final lightweight global RY rotation on all qubits
        for i in range(self.n_qubits):
            qml.RY(phi=self.gamma, wires=[i])
