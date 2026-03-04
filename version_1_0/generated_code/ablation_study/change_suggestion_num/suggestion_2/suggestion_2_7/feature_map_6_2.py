import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Block-Indexed Dual-Axis Map with Layered Bipartite & CZ Global Entanglement

    This quantum feature map encodes an 80-dimensional PCA-reduced input by partitioning it into 8 non-overlapping blocks,
    each corresponding to 10 features that are encoded on a 10-qubit register (the simulator operates on 10 qubits).
    Within each block (indexed by k, with k=1,...,8), for every qubit (indexed by j, with j=1,...,10), the following
    operations are applied:
      1. An RY rotation with angle = 2π · x, linearly encoding the feature value.
      2. An RZ rotation with angle = π/6 + (j + 2 · (k-1)) · (π/12), introducing block-indexed phase modulation.

    After encoding each block, an intra-block entanglement is established via a fixed CNOT ladder between consecutive qubits.
    Then, to integrate local features into a global kernel, two layers of global entanglement are applied:
      a. A bipartite entanglement layer that pairs qubits between the first and second halves of the register
         (e.g. pairing qubits 0 with 5, 1 with 6, etc.)
      b. A uniform CZ ring network that cyclically connects all qubits.

    The overall circuit corresponds to:
        Φ(x) = E^{global}_{CZ} · E^{global}_{bipartite} · ∏_{k=1}^{8} [ E^{(k)}_{CNOT} · ⨂_{j=1}^{10} ( R_z(π/6 + (j + 2·(k-1))·(π/12)) · R_y(2π · x_{10·(k-1)+j}) ) ] |0⟩^(⊗10)

    Note:
      - x must be an 80-dimensional NumPy array with values in [0, 1].
      - Although the feature map is defined for an arbitrary number of qubits, it is executed on a 10-qubit simulator
        for this specific application.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, base_phase: float = np.pi / 6, phase_stride: float = np.pi / 12) -> None:
        """
        Initialize the Block-Indexed Dual-Axis Map with Layered Bipartite & CZ Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            scaling (float, optional): Scaling factor for the RY rotations (default = 2π).
            base_phase (float, optional): Base phase offset for the RZ rotations (default = π/6).
            phase_stride (float, optional): Stride for the phase increment in RZ rotations (default = π/12).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.base_phase: float = base_phase
        self.phase_stride: float = phase_stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map.

        The construction follows these steps:
          1. Divide the 80-dimensional input x into 8 blocks (num_blocks), each consisting of 10 features.
          2. For each block k (0-indexed internally, corresponding to block number k+1) and each qubit j (0-indexed,
             corresponding to j+1):
             - Apply an RY rotation with angle = scaling * x_value.
             - Apply an RZ rotation with angle = base_phase + ((j+1) + 2*k) * phase_stride.
          3. Apply an intra-block entanglement: a fixed CNOT ladder across qubits 0 to n_qubits-1.
          4. After processing all blocks, incorporate global entanglement in two layers:
             a. Bipartite entanglement: Pair qubits from the first half with corresponding qubits in the second half
                (e.g., qubit 0 with 5, 1 with 6, etc.) using CNOT gates.
             b. Uniform CZ ring network: Connect each qubit to its neighbor in a cyclic fashion using CZ gates.

        Args:
            x (np.ndarray): Input data of shape (80,), with each element in [0, 1].
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by n_qubits {self.n_qubits}.")
        
        num_blocks: int = total_features // self.n_qubits  # Expected to be 8 for an 80-dimensional input
        
        # Process each block
        for block in range(num_blocks):
            # Local encoding for block 'block'
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # Linear encoding: RY rotation with angle = 2π * x[feature_index]
                angle_ry: float = self.scaling * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])
                
                # Phase encoding: RZ rotation with block-indexed phase offset
                # Original formula (1-indexed): φ = π/6 + (j + 2*(k-1))·(π/12)
                # For 0-indexed implementation, use: φ = base_phase + ((qubit + 1) + 2*block) * phase_stride
                angle_rz: float = self.base_phase + ((qubit + 1) + 2 * block) * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Intra-block entanglement: Apply a fixed CNOT ladder across the qubits in the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
        
        # Global entanglement stage
        # 1. Bipartite entanglement: Pair qubits in the first half with those in the second half
        half: int = self.n_qubits // 2
        for i in range(half):
            # This pairs qubit i with qubit i + half (e.g., 0 with 5, 1 with 6, etc.)
            qml.CNOT(wires=[i, i + half])
        
        # 2. Uniform CZ ring network: Connect each qubit to its neighbor in a circular (ring) topology
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
