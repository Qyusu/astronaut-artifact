import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class DCT_UGURFMFeatureMap(BaseFeatureMap):
    """DCT-Enhanced Global Uniform Ring Feature Map (DCT-UGURFM).

    This quantum feature map first applies a fixed DCT transformation to the 80-dimensional PCA-reduced
    MNIST input vector x. In particular, the input is transformed via y = M_DCT x, where M_DCT is an
    80×80 fixed DCT (Discrete Cosine Transform) matrix (with orthonormal columns). The mixed vector y is
    then partitioned into 10 blocks of 8 features each, with each block assigned to one qubit on a 10-qubit
    device. On each qubit, a uniform cyclic sequence of rotation gates is applied in the order RY, RX, RZ
    (repeated as necessary), with rotation angles computed as (alpha · y_i), where alpha is a fixed scaling
    parameter (typically chosen as 2π).

    After the local rotation encoding, a second global mixing layer is applied. This layer is implemented
    as a fixed permutation (realized via a cyclic shift using SWAP gates) on the 10-qubit register, which
    serves as a proxy for a fixed random circulant unitary defined on the 10-qubit space. Finally, a closed-
    loop ring entanglement layer is applied using controlled-RZ (CRZ) gates. For each qubit j, the phase
    of its CRZ gate (applied between qubit j and qubit ((j+1) mod 10)) is set to beta times the average
    of the 8 features in the corresponding block, i.e., beta · (1/8)*sum(y_block).

    Overall, the circuit implements the transformation:

        Let M_DCT ∈ ℝ^(80×80) be the fixed DCT matrix and y = M_DCT x.
        Partition y into blocks y^(j) ∈ ℝ^8, for j = 1,…,10.
        For each qubit j, define
            U_rot^(j) = ∏_(k=1)^8 R_G(alpha · y_(8(j-1)+k)),
        with rotation gates R_G applied in cyclic order (RY, RX, RZ, …).
        Next, apply a global mixing unitary U_circ (implemented here as a cyclic permutation via SWAP gates).
        Then, define the entanglement operator
            U_ent = ∏_(j=1)^10 CRZ^(j → (j+1 mod 10))(beta · (1/8) ∑_(k=1)^8 y_(8(j-1)+k)).

        Thus, the overall feature map is given by:
            |Φ(x)⟩ = U_ent · U_circ · (⊗_(j=1)^10 U_rot^(j)) |0⟩^(⊗10).

    Note:
        - The parameters alpha and beta are fixed scaling factors (defaulting to 2π) that can be tuned
          via simulation calibration.
        - The DCT matrix is computed using the standard DCT-II formulation with orthonormal normalization.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 2 * np.pi, beta: float = 2 * np.pi, dct_matrix: np.ndarray = None) -> None:
        """Initialize the DCT-UGURFM feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
            alpha (float, optional): Scaling factor for rotation angles. Defaults to 2π.
            beta (float, optional): Scaling factor for entanglement phases. Defaults to 2π.
            dct_matrix (np.ndarray, optional): An 80×80 fixed DCT matrix. If None, a DCT-II matrix with orthonormal
                normalization is generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) must evenly divide 80.")
        self.block_size = 80 // self.n_qubits  # Should be 8 when n_qubits is 10

        self.alpha = alpha
        self.beta = beta

        # Initialize the DCT matrix (80×80). If provided, use it; otherwise, generate using DCT-II formula.
        if dct_matrix is None:
            self.dct_matrix = self._create_dct_matrix(80)
        else:
            if dct_matrix.shape != (80, 80):
                raise ValueError(f"dct_matrix must have shape (80, 80), but got {dct_matrix.shape}.")
            self.dct_matrix = dct_matrix

    def _create_dct_matrix(self, N: int) -> np.ndarray:
        """Generate the N×N DCT-II matrix with orthonormal normalization.

        Args:
            N (int): Dimension of the DCT matrix.

        Returns:
            np.ndarray: The N×N orthonormal DCT-II matrix.
        """
        M = np.zeros((N, N))
        factor = np.sqrt(2.0 / N)
        for i in range(N):
            for j in range(N):
                if i == 0:
                    M[i, j] = np.sqrt(1.0 / N)
                else:
                    M[i, j] = factor * np.cos(np.pi * (j + 0.5) * i / N)
        return M

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the DCT-Enhanced Global Uniform Ring Feature Map.

        This method first transforms the input x via the DCT matrix to obtain y = M_DCT * x, partitions y
        into blocks, and encodes each block on a dedicated qubit using a fixed cyclic sequence of rotations
        (RY, RX, RZ). Then, a global mixing unitary is applied via a cyclic permutation (implemented with SWAP
        gates), followed by a ring entanglement layer using CRZ gates whose phases are computed based on the
        average of the features in each block.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must have 80 elements, but got {x.shape[0]}.")

        # Global DCT mixing: compute y = M_DCT * x
        y = np.dot(self.dct_matrix, x)

        # Define the fixed cyclic rotation sequence: [RY, RX, RZ]
        rotation_sequence = [qml.RY, qml.RX, qml.RZ]

        # Local rotation layer: for each qubit, apply rotations based on its assigned block of 8 features
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]
            for idx, feature in enumerate(block):
                angle = self.alpha * feature
                rotation_gate = rotation_sequence[idx % len(rotation_sequence)]
                rotation_gate(phi=angle, wires=qubit)

        # Global mixing unitary (U_circ): implement as a cyclic permutation of the qubits using SWAP gates
        # This cyclically shifts the qubits; for example, with 10 qubits, the effect is to map:
        # qubit 0 → qubit 1, qubit 1 → qubit 2, …, and qubit 9 → qubit 0.
        for i in range(self.n_qubits - 1, 0, -1):
            qml.SWAP(wires=[i - 1, i])

        # Entanglement layer (U_ent): apply CRZ gates in a closed ring
        # For each qubit, compute the phase as beta * (average of the block's features)
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]
            phase = self.beta * (np.sum(block) / self.block_size)
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=phase, wires=[qubit, next_qubit])
