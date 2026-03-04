import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    PCA-Guided Block Preprocessing Map with Two-Tier Global Entanglement

    In this design, an 80-dimensional input (assumed to be PCA-reduced) is partitioned into 8 blocks of 10 features.
    For each block, a fixed linear transformation T^(k), simulated here by a block-specific circulant matrix derived
    from PCA loadings (using a cosine-based deterministic function), projects the local features onto discriminative axes.
    The transformed features are then encoded via dual-axis rotations:
      - An RY rotation with angle = 2π times the transformed feature value
      - An RZ rotation with a qubit‐dependent phase offset φ(j) = π/4 + (j)* (π/8) [with j starting at 0]
    After local encoding, an intra-block CNOT ladder is applied to capture local correlations.

    Global interactions are integrated with a two-tier strategy executed after all blocks have been encoded on the 10
    qubits (the circuit reuses the same qubit register for sequential block encoding):
      1. A cyclic CZ (Controlled-Z) ring network
      2. A CNOT star configuration with a predetermined hub qubit
    
    Note: Although the design conceptually considers 80 qubits arranged as 8 registers of 10 qubits each, here the
          feature map is implemented on a simulator with 10 qubits by sequentially encoding the 8 blocks.
    
    The overall unitary transformation is given by:

      Φ(x) = E_CNOT^(star) · E_CZ^(global) · ∏_{k=1}^{8} [E_CNOT^(k) · ⨂_{j=1}^{10} ( R_z(π/4 + (j-1)·(π/8)) · R_y(2π · (T^(k)x^(k))_j) )] |0⟩^(⊗10)
    
    where T^(k) is the fixed block transformation, and the circuit re-uses the 10-qubit register for each block.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, offset: float = np.pi / 4, phase_stride: float = np.pi / 8, hub: int = 0) -> None:
        """
        Initialize the PCA-Guided Block Preprocessing feature map.

        Args:
            n_qubits (int): Number of qubits in the register (should match the block size, e.g. 10).
            scaling (float, optional): Scaling factor for the RY rotations (default: 2π).
            offset (float, optional): Base phase offset for the RZ rotations (default: π/4).
            phase_stride (float, optional): Increment of phase per qubit for the RZ rotation (default: π/8).
            hub (int, optional): Hub qubit to be used in the CNOT star configuration (default: 0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.offset: float = offset
        self.phase_stride: float = phase_stride
        self.hub: int = hub

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The procedure is as follows:
          1. Partition the 80-dimensional input into blocks of length equal to the number of qubits (n_qubits).
             (E.g., for n_qubits = 10, there will be 8 blocks.)
          2. For each block k:
             a. Compute a fixed linear transformation T^(k) using a circulant matrix based on a cosine function shifted by k.
             b. Transform the block features: x^(k)_transformed = T^(k) x^(k).
             c. For each qubit j in the block:
                - Apply an RY rotation with angle = 2π · (x^(k)_transformed)_j.
                - Apply an RZ rotation with phase = π/4 + j·(π/8).
             d. Apply an intra-block CNOT ladder (sequential CNOTs) to entangle the qubits locally.
          3. After all blocks are processed (sequentially encoding information on the same register):
             a. Apply a cyclic CZ ring network across the qubits.
             b. Apply a CNOT star configuration using the hub qubit to enforce global entanglement.

        Args:
            x (np.ndarray): Input data of shape (80,). The input dimension must be divisible by n_qubits.
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} must be divisible by the number of qubits {self.n_qubits}.")

        # Determine the number of blocks (e.g., 80/10 = 8 blocks for a 10-qubit register)
        num_blocks: int = total_features // self.n_qubits

        # Helper function to generate a circulant matrix from a given vector
        def circulant_matrix(v: np.ndarray) -> np.ndarray:
            n: int = len(v)
            circ: np.ndarray = np.empty((n, n))
            for i in range(n):
                circ[i] = np.roll(v, i)
            return circ

        # Sequentially encode each block onto the same 10-qubit register
        for block in range(num_blocks):
            start_idx: int = block * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            block_features: np.ndarray = x[start_idx:end_idx]

            # Construct a block-specific fixed linear transformation T^(k)
            # Here we simulate the PCA loadings via a circulant matrix based on a cosine profile shifted by the block index
            first_row: np.ndarray = np.cos(np.linspace(0, np.pi, self.n_qubits) + block)
            T_k: np.ndarray = circulant_matrix(first_row)
            transformed_features: np.ndarray = np.dot(T_k, block_features)

            # Encode the transformed features using dual-axis rotations on each qubit
            for qubit in range(self.n_qubits):
                # First, RY rotation with angle = 2π * (transformed feature value)
                angle_ry: float = self.scaling * transformed_features[qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

                # Then, RZ rotation with a qubit-dependent phase offset: π/4 + (qubit)*(π/8)
                angle_rz: float = self.offset + qubit * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])

            # Intra-block entanglement: apply a CNOT ladder connecting adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage (applied after all block encodings on the same register)

        # 1. Apply a cyclic CZ ring network to interconnect the qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 2. Apply a CNOT star configuration using the designated hub qubit
        for qubit in range(self.n_qubits):
            if qubit != self.hub:
                qml.CNOT(wires=[self.hub, qubit])

        # End of feature map circuit construction
