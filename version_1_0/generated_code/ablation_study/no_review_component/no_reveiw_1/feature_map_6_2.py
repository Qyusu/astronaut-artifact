import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SymmetricInterleavedDualAxisBlockReuploadingFeatureMap(BaseFeatureMap):
    """Symmetric Interleaved Dual-Axis Block Reuploading Feature Map.

    This feature map takes an 80-dimensional input (obtained via PCA) and splits it into 10 blocks of 8 features.
    Each block is mapped to a single qubit (thus, it is assumed that n_qubits=10 for an 80-dimensional input).
    The encoding proceeds in several stages for each qubit/block:

      1. First Encoding Stage (R_{RZ}^{(q,1)}):
         Encode the first 4 features via R_z rotations with angles 2πλ * x. This provides a linear mapping of the
         first half of the block onto the phase of the qubit.

      2. Intermediate Entanglement Stage (U_local):
         Implemented globally across all qubits, this stage applies a ring of CNOT gates (connecting each qubit
         to its nearest neighbor) and, in addition, diagonal CNOT connections (pairing qubit i with qubit (i+2) mod n_qubits),
         thereby facilitating richer inter-block mixing.

      3. Second Encoding Stage (R_{RX}^{(q)}):
         Encode the remaining 4 features using R_x rotations with angles 2πλ * x, mapping the second half of the block.

      4. Reuploading Stage (R_{RZ}^{(q,2)}):
         Reinforce the encoding by applying another set of R_z rotations over all 8 features of the block.

      5. Final Global Entanglement (U_global):
         An all-to-all controlled-Z (CZ) network is applied over all qubits to integrate quantum states across blocks,
         maximizing phase interference and global feature interactions.

    The overall unitary transformation is used for quantum kernel evaluation as
       K(x,x') = |⟨0| U_global ∏_(q=1)^(10)[ R_{RZ}^{(q,1)} · U_local · R_{RX}^{(q)} · R_{RZ}^{(q,2)} ] |0⟩|^2.

    A scaling parameter 'lam' adjusts the encoding strength in the rotation gates. All operations are non-trainable.
    """
    def __init__(self, n_qubits: int = 10, block_size: int = 8, lam: float = 1.0) -> None:
        """Initialize the Symmetric Interleaved Dual-Axis Block Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            block_size (int, optional): Number of features per block. Default is 8 (resulting in 80 features total).
            lam (float, optional): Scaling factor λ for encoding strength. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = self.n_qubits * self.block_size
        self.lam: float = lam

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Symmetric Interleaved Dual-Axis Block Reuploading Feature Map.

        The circuit carries out the following steps:
          1. For each qubit (block), encode the first 4 features via R_z rotations.
          2. Apply a global intermediate entanglement stage with a ring of CNOTs and additional diagonal CNOTs.
          3. For each qubit, encode the remaining 4 features via R_x rotations.
          4. For each qubit, reupload the full block by applying R_z rotations on all 8 features.
          5. Apply a global entanglement stage using an all-to-all controlled-Z network.

        Args:
            x (np.ndarray): Input data vector of shape (total_features,). For default parameters, expected shape is (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Stage 1: First Encoding Stage using R_z for the first 4 features of each block
        for qubit in range(self.n_qubits):
            base_index = qubit * self.block_size
            for i in range(4):  # first 4 features
                feature_index = base_index + i
                angle = two_pi * self.lam * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])

        # Stage 2: Intermediate Entanglement Stage across qubits
        # Apply a ring of CNOTs (nearest neighbor connections)
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

        # Augment with diagonal connections: pairing qubit i with qubit (i+2) mod n_qubits
        for qubit in range(self.n_qubits):
            target = (qubit + 2) % self.n_qubits
            qml.CNOT(wires=[qubit, target])

        # Stage 3: Second Encoding Stage using R_x for the remaining 4 features of each block
        for qubit in range(self.n_qubits):
            base_index = qubit * self.block_size
            for i in range(4, self.block_size):  # features 5 to 8 (indices 4 to 7)
                feature_index = base_index + i
                angle = two_pi * self.lam * x[feature_index]
                qml.RX(phi=angle, wires=[qubit])

        # Stage 4: Reuploading Stage using R_z over the entire block (all 8 features)
        for qubit in range(self.n_qubits):
            base_index = qubit * self.block_size
            for i in range(self.block_size):
                feature_index = base_index + i
                angle = two_pi * self.lam * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])

        # Stage 5: Global Entanglement Stage using an all-to-all Controlled-Z (CZ) network
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
