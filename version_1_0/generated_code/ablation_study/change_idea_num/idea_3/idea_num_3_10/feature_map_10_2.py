import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockSpecificParameterOptimizationWithAllToAllGlobalEntanglement(BaseFeatureMap):
    """
    Block-Specific Parameter Optimization with All-to-All Global Entanglement Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 disjoint blocks, each consisting of 10 features.
    Within each block b, each feature is encoded onto a qubit through a dual-axis linear encoding sequence:
      - An R_y rotation with angle = α₍b₎ * x, where α₍b₎ is a block-specific scaling factor,
      - Followed by an R_z rotation with angle = β₍b₎ * x, where β₍b₎ is another block-specific scaling factor,
      - And then a fixed diagonal phase gate D(φ₍b₎) is applied (implemented via a PhaseShift gate with angle φ₍b₎).
    The parameters α₍b₎, β₍b₎, and φ₍b₎ are computed offline (via sensitivity analysis) and remain fixed (non-trainable).

    After encoding, local ring entanglement is induced within each block via nearest-neighbor CZ gates arranged in a cyclic
    topology (i.e., connecting qubits 0 → 1, 1 → 2, …, 8 → 9, with a closing CZ between qubit 9 and qubit 0).

    For global connectivity, an all-to-all entanglement pattern is applied among representative qubits from each block.
    The representative qubit for block b is selected using a mapping: rep = (b mod n_qubits), ensuring that on a 10-qubit
    simulator, the representatives for blocks 0 through 7 are distributed to distinct wires when possible.

    The overall unitary is given by:
      |Φ(x)⟩ = U_{all-to-all}^{global} [ ⨂_{b=0}^{7} ( U_{ring}^{(b)} ⨂_{j=0}^{9} ( D(φ₍b₎) R_z(β₍b₎ · x_{10b+j}) R_y(α₍b₎ · x_{10b+j}) ) ) ] |0⟩.

    Note:
      - This implementation is configured for a 10-qubit simulator.
      - The total number of input features must be 80 (i.e., 8 blocks of 10 features each).
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10,
                 alpha=None, beta=None, phi=None) -> None:
        """Initialize the Block-Specific Parameter Optimization with All-to-All Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (n_blocks * block_size must equal 80).
            alpha (float or list of floats, optional): Scaling factors for R_y rotations for each block.
                If a single float is provided, it is used for all blocks. Default is 2π.
            beta (float or list of floats, optional): Scaling factors for R_z rotations for each block.
                If a single float is provided, it is used for all blocks. Default is π/2.
            phi (float or list of floats, optional): Phase shift values for the fixed diagonal phase gate D(φ) for each block.
                If a single float is provided, it is used for all blocks. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = n_blocks * block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")

        # Set block-specific parameters; if not provided, use default values for all blocks
        if alpha is None:
            self.alpha = [2 * np.pi] * n_blocks
        elif isinstance(alpha, (int, float)):
            self.alpha = [alpha] * n_blocks
        else:
            if len(alpha) != n_blocks:
                raise ValueError(f"Length of alpha must be equal to n_blocks ({n_blocks}).")
            self.alpha = list(alpha)

        if beta is None:
            self.beta = [np.pi / 2] * n_blocks
        elif isinstance(beta, (int, float)):
            self.beta = [beta] * n_blocks
        else:
            if len(beta) != n_blocks:
                raise ValueError(f"Length of beta must be equal to n_blocks ({n_blocks}).")
            self.beta = list(beta)

        if phi is None:
            self.phi = [np.pi / 4] * n_blocks
        elif isinstance(phi, (int, float)):
            self.phi = [phi] * n_blocks
        else:
            if len(phi) != n_blocks:
                raise ValueError(f"Length of phi must be equal to n_blocks ({n_blocks}).")
            self.phi = list(phi)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block-Specific Parameter Optimization with All-to-All Global Entanglement feature map.
        
        The input vector x is assumed to have 80 features, partitioned into 8 blocks of 10 features each.
        In block b (for b = 0, …, n_blocks-1), for each feature j (0 ≤ j ≤ block_size-1):
          - Apply an R_y rotation with angle = α[b] * x[10*b + j].
          - Then apply an R_z rotation with angle = β[b] * x[10*b + j].
          - Then apply a PhaseShift gate with angle = φ[b] on the same qubit.
        Afterwards, a local ring entanglement is applied within each block using CZ gates between adjacent qubits
        (with a closing CZ gate between the last and the first qubit).
        A fixed representative qubit is selected for each block by mapping the block index b to a qubit via (b mod n_qubits).
        Finally, an all-to-all global entanglement is applied among these representative qubits by placing a CZ gate
        between every distinct pair.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        representatives = []
        
        # Process each block
        for b in range(self.n_blocks):
            start_idx = b * self.block_size
            # Encode features in block b on wires 0 to block_size-1
            for j in range(self.block_size):
                idx = start_idx + j
                # Apply dual-axis encoding with fixed phase gate D(φ)
                qml.RY(phi=self.alpha[b] * x[idx], wires=j)
                qml.RZ(phi=self.beta[b] * x[idx], wires=j)
                qml.PhaseShift(phi=self.phi[b], wires=j)
            
            # Local ring entanglement within block b
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select representative for block b; use (b mod n_qubits) for distribution on a 10-qubit simulator
            representatives.append(b % self.n_qubits)
        
        # All-to-all global entanglement: apply CZ gates between every pair of representative qubits
        num_reps = len(representatives)
        for i in range(num_reps):
            for j in range(i + 1, num_reps):
                qml.CZ(wires=[representatives[i], representatives[j]])
