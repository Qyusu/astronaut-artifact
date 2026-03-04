import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Noise-Resilient Block-Specific Preprocessing with Targeted Representative Entanglement

    This feature map partitions an input vector (e.g., an 80-dimensional PCA-reduced sample) into non-overlapping
    blocks. Each block (of length n_qubits, e.g. 10) undergoes a block-specific fixed linear transformation
    using a predetermined circulant matrix (acting as a proxy for matrices such as Hadamard or circulant).
    The transformed block is then encoded onto the qubits via an RY rotation (with angle = 2π * transformed value)
    and an RZ rotation (with qubit-dependent phase offset φ(j) = π/4 + j·(π/8), where j is 0-indexed).
    A fixed intra-block CNOT ladder is applied to entangle the qubits locally. Global entanglement is then
    achieved in a two-tier fashion: first, a CZ ring network cyclically interconnects the qubits, and second, a
    CNOT star configuration (using a designated hub qubit) furthers the integration of global information.
    Additionally, a supplementary layer applies CZ gates among a selected set of representative qubits
    (by default, qubits [0, 3, 6, 9], corresponding to qubits 1, 4, 7, and 10 in one-based indexing) in a
    fully connected pattern to capture higher-order inter-block correlations.

    Note: The parameters are fixed and non-trainable, and although optional error mitigation techniques such
          as Bit Flip Tolerance could be integrated to enhance noise resilience, they are not explicitly
          implemented here.

    The overall operation of the feature map can be summarized as:

        Φ(x) = E_{REP} · E_{CNOT}^{star} · E_{CZ}^{global} · ∏_{k=1}^{num_blocks} [ E_{CNOT}^{(k)} ⨂_{j=1}^{n_qubits} ( R_z(π/4 + j·(π/8)) · R_y(2π · (H^(k) · x^(k))_j) ) ] |0⟩^(⊗n_qubits)

    where H^(k) is the block-specific (circulant) transformation for block k.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, offset: float = np.pi / 4,
                 phase_stride: float = np.pi / 8, hub: int = 0, representative_qubits: list = None) -> None:
        """
        Initialize the Noise-Resilient Block-Specific Preprocessing feature map.

        Args:
            n_qubits (int): Number of qubits for encoding (e.g., 10 for an 80-dimensional input with 8 blocks).
            scaling (float, optional): Scaling factor for RY rotations (default: 2π).
            offset (float, optional): Base phase offset for RZ rotations (default: π/4).
            phase_stride (float, optional): Increment for RZ rotation phase per qubit (default: π/8).
            hub (int, optional): Fixed hub qubit for CNOT star configuration (default: 0).
            representative_qubits (list, optional): List of qubit indices for targeted representative entanglement.
                                                    Defaults to [0, 3, 6, 9].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.offset: float = offset
        self.phase_stride: float = phase_stride
        self.hub: int = hub

        # Set default representative qubits if not provided.
        if representative_qubits is None:
            self.representative_qubits = [0, 3, 6, 9]
        else:
            self.representative_qubits = representative_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        Procedure:
          1. Partition the input vector into blocks of length 'n_qubits'.
          2. For each block:
             a. Apply a fixed, block-specific linear transformation using a predetermined circulant matrix.
             b. For each qubit in the block, apply an RY rotation with angle = scaling * (transformed feature)
                and an RZ rotation with angle = offset + (qubit index) * phase_stride.
             c. Apply a fixed intra-block CNOT ladder to entangle the qubits locally.
          3. Global entanglement:
             a. Apply a CZ ring network to cyclically interconnect the qubits.
             b. Apply a CNOT star configuration using a designated hub qubit.
             c. Apply a supplementary fully-connected CZ entangler among representative qubits
                (targeted representative entanglement) to capture higher-order correlations.
          4. (Optionally, error mitigation techniques could be integrated here for enhanced noise resilience.)

        Args:
            x (np.ndarray): Input data of shape (input_dimension,), where input_dimension must be divisible by n_qubits.
                            For example, an 80-dimensional vector when n_qubits is 10.
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} must be divisible by the number of qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits  # e.g., 8 blocks for an 80-dimensional input with 10 qubits

        # Helper function to construct a circulant matrix given the first row vector
        def circulant_matrix(v: np.ndarray) -> np.ndarray:
            n: int = len(v)
            circ: np.ndarray = np.empty((n, n))
            for i in range(n):
                circ[i] = np.roll(v, i)
            return circ

        # Process each block of features
        for block in range(num_blocks):
            start_idx: int = block * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            block_features: np.ndarray = x[start_idx:end_idx]

            # Define a block-specific first row for the circulant matrix transformation
            # Using a deterministic function: sine of a linear space shifted by the block index
            first_row: np.ndarray = np.sin(np.linspace(0, np.pi, self.n_qubits) + block)
            transformation_matrix: np.ndarray = circulant_matrix(first_row)

            # Apply the block-specific linear transformation
            transformed_features: np.ndarray = np.dot(transformation_matrix, block_features)

            # Encode the transformed features onto the qubits
            for qubit in range(self.n_qubits):
                # RY rotation: angle is determined by 2π * transformed feature value
                angle_ry: float = self.scaling * transformed_features[qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

                # RZ rotation: phase offset is offset + (qubit index) * phase_stride
                angle_rz: float = self.offset + qubit * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])

            # Intra-block entanglement: apply a CNOT ladder to connect qubits sequentially
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage
        # 1. CZ ring network: cyclically interconnect all qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 2. CNOT star configuration: use the fixed hub qubit to connect to all other qubits
        for qubit in range(self.n_qubits):
            if qubit != self.hub:
                qml.CNOT(wires=[self.hub, qubit])

        # 3. Targeted representative entanglement: apply CZ gates among selected representative qubits
        reps: list = self.representative_qubits
        num_reps: int = len(reps)
        for i in range(num_reps):
            for j in range(i + 1, num_reps):
                qml.CZ(wires=[reps[i], reps[j]])

        # Optional: Insert error mitigation techniques such as Bit Flip Tolerance here if desired.
