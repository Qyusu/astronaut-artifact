import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Block Preprocessing Map with Full Global Entanglement

    This feature map partitions an 80-dimensional PCA-reduced input vector into non-overlapping blocks
    where each block consists of 'n_qubits' features. For each block, a fixed, predetermined orthogonal
    matrix O (of dimension n_qubits x n_qubits) is applied to perform a linear transformation on the
    block's feature vector, mixing the features in a controlled and non-trainable manner.
    The transformed features are then encoded on 'n_qubits' by applying:
      - An RY rotation with an angle equal to 2π times the transformed feature value.
      - A parallel RZ rotation with a qubit-dependent phase offset given by φ(j) = π/4 + j·(π/8) [with j starting at 0].
    Within each block, an intra-block CNOT ladder entangles the qubits to capture local correlations.

    For global connectivity, a two-tier entanglement strategy is employed:
      1. A CZ ring network interconnects the qubits cyclically.
      2. A CNOT star configuration, with a fixed hub qubit, further entangles the qubits.
      3. Finally, a fully connected entangler is applied by executing CZ gates between every distinct pair of qubits.

    The overall operator is given by:

        Φ(x) = E_{FC} · E_{CNOT}^{star} · E_{CZ}^{global} · ∏_{k=1}^{num_blocks} [ E_{CNOT}^{(k)} ⨂_{j=1}^{n_qubits} ( R_z(π/4 + j·(π/8)) · R_y(2π · (O · x^{(k)})_j) ) ] |0⟩^(⊗n_qubits)

    Note: The input dimension must be divisible by the number of qubits. For an 80-dimensional input, n_qubits should 
    satisfy 80 mod n_qubits = 0. In our case, the code is intended for a 10-qubit simulator (8 blocks of 10 features each).
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, offset: float = np.pi / 4,
                 phase_stride: float = np.pi / 8, hub: int = 0) -> None:
        """
        Initialize the Block Preprocessing Map with Full Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits used for encoding (e.g., 10 for an 80-dimensional input divided into 8 blocks).
            scaling (float, optional): Scaling factor for RY rotations (default: 2π).
            offset (float, optional): Base phase offset for RZ rotations (default: π/4).
            phase_stride (float, optional): Increment for phase offset in RZ rotations (default: π/8).
            hub (int, optional): The fixed hub qubit for the CNOT star configuration (default: 0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.offset: float = offset
        self.phase_stride: float = phase_stride
        self.hub: int = hub

        # Generate a fixed and predetermined orthogonal matrix O of size (n_qubits x n_qubits).
        # Using a fixed seed ensures reproducibility of this non-trainable transformation.
        rng = np.random.default_rng(42)
        A = rng.standard_normal((n_qubits, n_qubits))
        # QR decomposition yields an orthogonal matrix Q
        Q, _ = np.linalg.qr(A)
        self.O: np.ndarray = Q

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map.

        The procedure is as follows:
          1. The 80-dimensional input vector 'x' is divided into blocks, where each block has a length equal to n_qubits.
          2. For each block:
             a. A fixed orthogonal matrix O is applied as a linear transformation to the block,
                mixing the features.
             b. For each qubit in the block:
                - An RY rotation is applied with angle = scaling * (transformed feature).
                - An RZ rotation is applied with angle = offset + (qubit index) * phase_stride.
             c. An intra-block CNOT ladder entangles the qubits locally.
          3. Global entanglement is performed after all blocks have been processed via:
             a. A CZ ring network that cyclically connects the qubits.
             b. A CNOT star configuration using a fixed hub qubit.
             c. A fully connected entangler: CZ gates applied between every pair of qubits.

        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized to [0, 1].
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} must be divisible by the number of qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits  # For an 80-dimensional input, typically 8 blocks when n_qubits=10

        # Process each block sequentially
        for block in range(num_blocks):
            # Extract the current block of features
            start_idx: int = block * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            block_features = x[start_idx:end_idx]

            # Apply the fixed orthogonal transformation to mix features in the block
            transformed_features: np.ndarray = np.dot(self.O, block_features)
            
            # Encode the transformed features on the qubits
            for qubit in range(self.n_qubits):
                # RY rotation: amplitude encoding with a scaling factor
                angle_ry: float = self.scaling * transformed_features[qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

                # RZ rotation: phase encoding with a fixed offset plus qubit-dependent stride
                angle_rz: float = self.offset + qubit * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Intra-block entanglement: CNOT ladder connecting qubits in succession within the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage
        # 1. CZ ring network: cyclically interconnect qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 2. CNOT star configuration: use the fixed hub qubit to entangle with all other qubits
        for qubit in range(self.n_qubits):
            if qubit != self.hub:
                qml.CNOT(wires=[self.hub, qubit])

        # 3. Fully connected entangler: apply CZ gates between every distinct pair of qubits to capture high-order correlations
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
