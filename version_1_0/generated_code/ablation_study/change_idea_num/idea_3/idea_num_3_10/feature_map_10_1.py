import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisWithSupplementalRxAndLayeredGlobalEntanglement(BaseFeatureMap):
    """
    Dual-Axis with Supplemental Rₓ and Layered Global Entanglement Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 fixed blocks of 10 features each.
    In each block, each feature is encoded onto a qubit using a linear encoding that consists of:
      1. An R_y rotation with angle α * x, where α is a tunable scaling factor (e.g. nominally set to 2π),
      2. Followed by an R_z rotation with angle β * x, where β is a fixed scaling constant,
      3. Then a supplemental fixed Rₓ rotation is applied with a constant angle γ,
      4. And finally a fixed diagonal phase gate D(φ) is applied (implemented as a PhaseShift gate with angle φ).
    This sequence, D(φ) · Rₓ · R_z(β·x) · R_y(α·x), ensures non‐trainable, linear encoding with enriched
    phase diversity.

    After local encoding, a local ring entanglement is applied in each block using nearest-neighbor CZ gates
    arranged in a cyclic pattern to thoroughly mix intra-block correlations.

    To capture global inter-block relationships, a two-stage global entanglement strategy is employed:
      - U_star^(global): A star entanglement layer aggregates information from each block by connecting a
        fixed representative qubit (determined by mapping the block index to a qubit via (b mod n_qubits)) to a
        central hub (taken from block 0).
      - U_ring^(global): A subsequent ring entanglement layer connects these representative qubits sequentially
        in a closed loop.

    The overall unitary is given by:
      |Φ(x)⟩ = U_ring^(global) · U_star^(global) · [ ⨂_{b=0}^{7} ( U_ring^(b) · ⨂_{j=0}^{9} D(φ) Rₓ(γ) R_z(β · x_{10b+j}) R_y(α · x_{10b+j}) ) ] |0⟩.

    This implementation is configured for a 10-qubit simulator and assumes the input vector has 80 features.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10,
                 alpha: float = 2 * np.pi, beta: float = np.pi / 2, phi: float = np.pi / 4,
                 gamma: float = np.pi / 4) -> None:
        """Initialize the Dual-Axis with Supplemental Rₓ and Layered Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of fixed blocks to partition the input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (n_blocks*block_size must equal 80).
            alpha (float, optional): Scaling factor for R_y rotations. Default is 2π.
            beta (float, optional): Scaling factor for R_z rotations. Default is π/2.
            phi (float, optional): Phase shift for the fixed diagonal phase gate D(φ). Default is π/4.
            gamma (float, optional): Fixed rotation angle for the supplemental Rₓ gate. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.total_features = n_blocks * block_size
        if self.total_features != 80:
            raise ValueError(f"Total features (n_blocks * block_size) must equal 80, but got {self.total_features}.")
        self.alpha = alpha
        self.beta = beta
        self.phi = phi
        self.gamma = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dual-Axis with Supplemental Rₓ and Layered Global Entanglement feature map.

        The input x is assumed to have 80 features, partitioned into 8 blocks of 10 features each.
        For each block b (0 ≤ b ≤ 7) and for each feature j (0 ≤ j ≤ 9) in that block:
          1. Apply R_y with angle = alpha * x[10*b + j].
          2. Then apply R_z with angle = beta * x[10*b + j].
          3. Apply a fixed Rₓ rotation with angle gamma.
          4. Apply a fixed PhaseShift (diagonal phase gate D(φ)) with angle phi.
        After encoding all features in a block, perform local ring entanglement using CZ gates in a cyclic pattern
        on wires 0 to 9.

        For global connectivity, fixed representative qubits are selected from each block via:
            rep = (b mod n_qubits), for b = 0, 1, ..., 7.
        Then, the representatives are first connected in a star entanglement pattern using the representative from
        block 0 as the central hub, followed by a ring entanglement connecting the representatives in a closed loop.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        representatives = []

        # Process each block separately
        for b in range(self.n_blocks):
            start = b * self.block_size
            # Encode each feature in block b on wires 0 to block_size-1
            for j in range(self.block_size):
                idx = start + j
                # Dual-axis encoding with supplemental Rₓ and phase gate:
                qml.RY(phi=self.alpha * x[idx], wires=j)
                qml.RZ(phi=self.beta * x[idx], wires=j)
                qml.RX(phi=self.gamma, wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Apply local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select a fixed representative for the block
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Global Entanglement - Star Configuration:
        central_hub = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central_hub, rep])
        
        # Global Entanglement - Ring Configuration:
        num_reps = len(representatives)
        for i in range(num_reps - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
