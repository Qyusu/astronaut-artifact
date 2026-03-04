import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiScaleHybridEntanglementFeatureMapV3(BaseFeatureMap):
    """
    Multi-Scale Hybrid Entanglement Feature Map - V3

    This feature map embeds an 80-dimensional input (or more generally, n_qubits * block_count dimensional input) into
    a 10-qubit circuit (by default) through 8 sequential reuploading blocks. In each reuploading block, every qubit
    undergoes a RY(π * x) rotation followed by a RZ(2π * x) rotation, where x denotes the corresponding feature.

    After the reuploading stages, several entanglement layers are applied in sequence:
      1. U_star: A star entanglement layer where the first qubit (qubit 0) is connected via CZ gates to all other qubits.
      2. U_ring: A ring entanglement layer connecting each qubit with its immediate neighbor in a cyclic fashion.
      3. U_bridge: A bridge entanglement layer connecting qubits that are half the total number apart (e.g., qubit 0 with qubit 5 in a 10-qubit system).
      4. U_cluster: A cluster entanglement stage that applies CZ gates within two clusters (first half and second half of the qubits).
      5. U_global: A global entanglement layer that applies pairwise CZ gates across all qubits.

    The overall unitary transformation is given by:

      |Φ(x)⟩ = U_global · U_cluster · U_bridge · U_ring · U_star · (∏_(j=1)^block_count U_reupload^(j)(x)) |0⟩^(⊗n_qubits)

    where
      U_reupload^(j)(x) = ⨂_(i=1)^(n_qubits) [ RY(π · x_(n_qubits*(j-1)+i)) RZ(2π · x_(n_qubits*(j-1)+i)) ].

    Note:
      - By default, the circuit is designed for 10 qubits and an 80-dimensional input (8 blocks × 10 features per block).
      - The implementation is written in a way that it can generalize to other qubit counts if the input dimensionality
        matches n_qubits * block_count.
    """
    def __init__(self, n_qubits: int, block_count: int = 8, 
                 ry_factor: float = np.pi, rz_factor: float = 2 * np.pi) -> None:
        """
        Initialize the Multi-Scale Hybrid Entanglement Feature Map - V3.

        Args:
            n_qubits (int): Number of qubits in the circuit. For an 80-dimensional input, this is typically set to 10.
            block_count (int, optional): Number of sequential reuploading blocks. Defaults to 8.
            ry_factor (float, optional): Scaling factor for RY rotations. Defaults to π.
            rz_factor (float, optional): Scaling factor for RZ rotations. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_count: int = block_count
        self.ry_factor: float = ry_factor
        self.rz_factor: float = rz_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Multi-Scale Hybrid Entanglement Feature Map - V3.

        The circuit applies a sequence of 8 reuploading blocks, where in each block every qubit is rotated using
        RY and RZ gates based on the input data. This is followed by a series of entanglement layers that include a star,
        ring, bridge, cluster, and global entanglement based on CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * block_count,). For a default 10-qubit system
                            with 8 blocks, the input should have 80 features.
        """
        expected_dim = self.n_qubits * self.block_count
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_qubits * block_count ({expected_dim}).")

        # 1. Reuploading Blocks: Apply sequential blocks of rotations for each qubit based on the corresponding features.
        for block in range(self.block_count):
            for qubit in range(self.n_qubits):
                feature_index = block * self.n_qubits + qubit
                # Apply RY rotation with angle π * x[feature_index]
                qml.RY(phi=self.ry_factor * x[feature_index], wires=[qubit])
                # Apply RZ rotation with angle 2π * x[feature_index]
                qml.RZ(phi=self.rz_factor * x[feature_index], wires=[qubit])

        # 2. Star Entanglement: Connect the first qubit (qubit 0) with every other qubit using CZ gates.
        for target in range(1, self.n_qubits):
            qml.CZ(wires=[0, target])

        # 3. Ring Entanglement: Connect each qubit with its immediate neighbor in a cyclic manner.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 4. Bridge Entanglement: Connect qubits that are half the total number apart.
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])
        
        # 5. Cluster Entanglement: Group qubits into two clusters (first half and second half) and entangle internally.
        if self.n_qubits % 2 == 0:
            half = self.n_qubits // 2
            # First cluster: qubits 0 to half-1
            for i in range(0, half):
                for j in range(i + 1, half):
                    qml.CZ(wires=[i, j])
            # Second cluster: qubits half to n_qubits-1
            for i in range(half, self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

        # 6. Global Entanglement: Apply pairwise CZ gates across all qubits.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
