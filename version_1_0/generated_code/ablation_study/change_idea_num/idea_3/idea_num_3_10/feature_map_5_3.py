import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SequentialGlobalEntanglementWithShallowPostProcessing(BaseFeatureMap):
    """
    Sequential Global Entanglement with Shallow Post-Processing Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks of 10 features each.
    Within each block, each feature is encoded via an R_y rotation with an angle of 2π multiplied by the
    normalized feature value (or a scaled version thereof using an adaptive parameter α), ensuring a strictly
    linear, non-trainable encoding. A local ring entanglement is then executed within each block using
    nearest-neighbor CZ gates in a cyclic fashion, effectively mixing intra-block features.

    To capture inter-block correlations, a fixed representative is chosen from each block. In this
    implementation, the representative for block b is determined as (b mod n_qubits), which for a 10-qubit
    simulator yields distinct representatives for blocks 0 through 7. These representative qubits are then
    connected in a global ring configuration via CZ gates. Immediately afterward, a shallow global ring
    entanglement post‐processing layer is applied, optionally incorporating phase correction via a configurable
    PhaseShift gate to mitigate systematic phase errors.

    The overall unitary is given by:
      |Φ(x)⟩ = U_{ring}^{global,post} · U_{ring}^{global} · ⨂_{b=0}^{7} [ U_{ring}^{(b)} · ⨂_{j=1}^{10} R_y(α · x_{10b+j}) ] |0⟩,
    where α is nominally 2π (and can be adaptively tuned) and the post-processing layer applies an additional
    global ring entanglement with optional phase correction (φ_corr).

    Note:
      - The design assumes the input vector has 80 features (8 blocks of 10 features each) and is executed
        on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10, 
                 alpha: float = 2 * np.pi, phi_corr: float = 0.0) -> None:
        """Initialize the Sequential Global Entanglement with Shallow Post-Processing feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_blocks (int, optional): Number of blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10.
                                          (n_blocks * block_size must equal 80.)
            alpha (float, optional): Scaling factor for the R_y rotation angles. Nominally 2π. Default is 2π.
            phi_corr (float, optional): Phase correction parameter for the shallow post-processing global ring entanglement layer.
                                        Default is 0.0 (no phase correction).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = self.n_blocks * self.block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must be 80, but got {self.total_features}.")
        self.alpha = alpha
        self.phi_corr = phi_corr

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sequential Global Entanglement with Shallow Post-Processing feature map.
        
        The input vector x (of shape (80,)) is partitioned into 8 blocks of 10 features each. For each block b:
          1. Each feature is embedded onto a qubit via an R_y rotation with angle = alpha * x_{10b+j} (for j = 1,...,10),
             applied on wires 0 to 9.
          2. A local ring entanglement is applied using CZ gates connecting neighboring qubits and a closing gate
             between the last and the first qubit of the block.
        After processing all blocks sequentially, representative qubits are selected for global entanglement.
        Here, the representative for block b is defined as (b mod n_qubits), yielding distinct representatives for
        blocks 0 through 7. Global inter-block entanglement is then applied in two stages:
          - Stage 1 (Global Ring Entanglement): Connect the representatives in a closed ring using CZ gates.
          - Stage 2 (Shallow Post-Processing): Reapply a global ring entanglement layer on the same representatives,
            optionally preceded by a PhaseShift gate with angle phi_corr for phase correction.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        # List to store the representative qubit for each block
        representatives = []
        
        # Process each block sequentially
        for b in range(self.n_blocks):
            # Embed features of block b using R_y rotations on wires 0 to (block_size - 1)
            for j in range(self.block_size):
                feature_index = b * self.block_size + j
                angle = self.alpha * x[feature_index]
                qml.RY(phi=angle, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select the representative for block b.
            # Here, although the design mentions the first qubit of each block, to ensure distinct global representatives
            # on a 10-qubit simulator, we define the representative as (b mod n_qubits).
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Global Ring Entanglement Stage 1: Connect representatives in a ring
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
        
        # Global Ring Entanglement Stage 2 (Shallow Post-Processing): Reapply a ring entanglement with optional phase correction
        for i in range(num_reps - 1):
            qml.PhaseShift(phi=self.phi_corr, wires=representatives[i + 1])
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.PhaseShift(phi=self.phi_corr, wires=representatives[0])
        qml.CZ(wires=[representatives[-1], representatives[0]])
