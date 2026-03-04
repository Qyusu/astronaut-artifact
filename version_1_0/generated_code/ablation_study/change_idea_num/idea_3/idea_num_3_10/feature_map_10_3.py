import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisWithSupplementalRxAndLayeredGlobalEntanglement(BaseFeatureMap):
    """
    Dual-Axis with Supplemental Rₓ and Layered Global Entanglement Feature Map.

    This feature map partitions an 80-dimensional normalized input into 8 disjoint blocks (each of 10 features).
    In each block, every feature is encoded onto a qubit using a sequential encoding pipeline that consists of:
      1. An R_y rotation with angle = α * x, where α is a tunable scaling factor determined by offline calibration,
      2. Followed by an R_z rotation with angle = β * x, where β is a fixed scaling factor,
      3. Then a fixed Rₓ rotation is applied (pre-phase augmentation) with a constant angle γ,
      4. And finally, a fixed diagonal phase gate D(φ) is applied (implemented as a PhaseShift gate with parameter φ).
    This dual-axis encoding with supplemental Rₓ and phase enrichment provides a linear, non-trainable mapping
    from classical data to quantum states.

    Within each block, local ring entanglement is implemented using nearest-neighbor CZ gates arranged in a cyclic
    topology (i.e. connecting qubits 0→1, 1→2, ..., 8→9, and finally qubit 9→0) to effectively mix intra-block
    correlations.

    For capturing inter-block (global) correlations, a layered global entanglement strategy is applied:
      - A star entanglement layer aggregates information by connecting fixed representative qubits from each block
        to a central hub. Here, the representative for block b is chosen by mapping b to a qubit index via (b mod n_qubits),
        which yields distinct representatives (e.g. for 8 blocks on a 10-qubit simulator, the representatives will be wires 0, 1, …, 7).
      - This is followed by a ring entanglement layer that connects these representative qubits in a closed loop.

    The overall unitary is given by:
      |Φ(x)⟩ = U_ring^(global) · U_star^(global) · [ ⨂_{b=0}^{7} ( U_ring^(b) · ⨂_{j=0}^{9} ( D(φ) · Rₓ(γ) · R_z(β * x_{10b+j}) · R_y(α * x_{10b+j}) ) ) ] |0⟩

    Note:
      - This implementation assumes the input vector has 80 features (8 blocks of 10 features each) and is executed
        on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 8, block_size: int = 10,
                 alpha: float = 2 * np.pi, beta: float = np.pi / 2, phi: float = np.pi / 4,
                 gamma: float = np.pi / 4) -> None:
        """Initialize the Dual-Axis with Supplemental Rₓ and Layered Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_blocks (int, optional): Number of blocks to partition the 80-dimensional input. Default is 8.
            block_size (int, optional): Number of features per block. Default is 10 (n_blocks * block_size must equal 80).
            alpha (float, optional): Scaling factor for the R_y rotations. Default is 2π.
            beta (float, optional): Scaling factor for the R_z rotations. Default is π/2.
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
        """Construct the quantum circuit for the Dual-Axis with Supplemental Rₓ and Layered Global Entanglement feature map.
        
        The input vector x is assumed to have 80 features, partitioned into 8 blocks of 10 features each.
        For each block b (0 ≤ b ≤ 7) and for each feature j (0 ≤ j ≤ 9) in that block:
          - Apply R_y(α * x[10*b + j]) on qubit j,
          - Then apply R_z(β * x[10*b + j]) on qubit j,
          - Then apply Rₓ(γ) on qubit j (a fixed rotation),
          - Then apply a PhaseShift(φ) gate on qubit j (representing D(φ)).
        After the encoding in each block, a local ring entanglement is applied using CZ gates in a cyclic pattern
        over wires 0, 1, ..., 9.

        For global connectivity, a representative qubit is chosen for each block using the mapping:
            representative = (b mod n_qubits),
        which for 8 blocks on a 10-qubit simulator yields representatives on wires 0, 1, 2, …, 7.
        Global entanglement is then performed in two stages:
          1. Star Entanglement: The representative from block 0 is selected as the central hub and connected via
             CZ gates to the representatives from blocks 1 to 7.
          2. Ring Entanglement: The representative qubits are sequentially connected in a closed loop using CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        representatives = []
        
        # Process each block
        for b in range(self.n_blocks):
            start_idx = b * self.block_size
            # In each block, encode features on wires 0 to block_size-1
            for j in range(self.block_size):
                idx = start_idx + j
                # Dual-axis encoding with supplemental Rₓ and phase gate:
                qml.RY(phi=self.alpha * x[idx], wires=j)
                qml.RZ(phi=self.beta * x[idx], wires=j)
                qml.RX(phi=self.gamma, wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Local ring entanglement within the block
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Select the representative for block b
            rep = b % self.n_qubits
            representatives.append(rep)
        
        # Global Star Entanglement: Use the representative from block 0 as a central hub
        central_hub = representatives[0]
        for rep in representatives[1:]:
            qml.CZ(wires=[central_hub, rep])
        
        # Global Ring Entanglement: Connect the representative qubits in a closed loop
        for i in range(len(representatives) - 1):
            qml.CZ(wires=[representatives[i], representatives[i + 1]])
        qml.CZ(wires=[representatives[-1], representatives[0]])
