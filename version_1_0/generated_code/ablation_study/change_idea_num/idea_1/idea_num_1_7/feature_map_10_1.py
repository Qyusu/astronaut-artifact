import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DCT_PURFMFeatureMap(BaseFeatureMap):
    """DCT-Permutation Uniform Ring Feature Map (DCT-PURFM).

    This feature map first applies a fixed Discrete Cosine Transform (DCT) to the 80-dimensional
    input vector x, producing y = M_DCT x, where M_DCT is an 80×80 DCT-II matrix with orthonormal
    normalization. The transformed vector y is then partitioned into 10 blocks of 8 features each, with
    each block assigned to a dedicated qubit on a 10-qubit device.

    On each qubit, a fixed cyclic sequence of rotations is applied in the order RY, RX, RZ (repeated as
    necessary), with each rotation angle computed as alpha times the corresponding element of y. After
    the local rotation encoding, a fixed permutation unitary U_perm is applied that cyclically shifts the
    qubits. In this implementation, U_perm is realized by a sequence of SWAP gates that maps:
      qubit 0 -> qubit 1, qubit 1 -> qubit 2, …, and qubit 9 -> qubit 0.

    Finally, a ring entanglement layer U_ent is applied via controlled-RZ (CRZ) gates connecting each qubit
    to its neighbor (with modulo 10 arithmetic). The phase for the CRZ gate on qubit j is set to beta times
    the normalized average (i.e., (1/8) times the sum) of the features in block j.

    Overall, the feature map transforms the input as follows:

        Let M_DCT ∈ ℝ^(80×80) be the fixed DCT matrix and compute y = M_DCT x.
        Partition y into blocks y^(j) ∈ ℝ^8, for j = 1,...,10.
        For each qubit j, define
            U_rot^(j) = ∏_(k=1)^8 R_G(α · y_(8(j-1)+k)),
        with the rotation gates R_G applied in cyclic order from {RY, RX, RZ}.
        Next, apply the permutation unitary U_perm that cyclically shifts the 10 qubits.
        Then, define the entangling unitary
            U_ent = ∏_(j=1)^10 CRZ^(j → (j+1 mod 10)) [β · (1/8) · Σ_(k=1)^8 y_(8(j-1)+k)].

        The overall feature map is given by:
            |Φ(x)⟩ = U_ent · U_perm · (⊗_(j=1)^10 U_rot^(j)) |0⟩^(⊗10).

    The fixed scaling factors α and β (defaulting to 2π) can be tuned via simulation calibration.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 2 * np.pi, beta: float = 2 * np.pi, dct_matrix: np.ndarray = None) -> None:
        """Initialize the DCT-PURFM feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
            alpha (float, optional): Scaling factor for rotation angles. Defaults to 2π.
            beta (float, optional): Scaling factor for entangling phases. Defaults to 2π.
            dct_matrix (np.ndarray, optional): A fixed 80×80 DCT (DCT-II) matrix with orthonormal normalization.
                If None, it is automatically generated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) must evenly divide 80.")
        self.block_size = 80 // self.n_qubits  # Expecting 8 features per block when n_qubits=10

        self.alpha = alpha
        self.beta = beta

        # Initialize the DCT matrix (80×80)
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
            np.ndarray: An N×N orthonormal DCT-II matrix.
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
        """Construct the quantum circuit for the DCT-PURFM feature map.

        This method first transforms the input x via the DCT matrix to obtain y = M_DCT x, partitions y
        into 10 blocks of 8 features, and applies a fixed cyclic rotation sequence to encode each block
        on a dedicated qubit. A fixed permutation unitary, realized by a sequence of SWAP gates, cyclically
        shifts the qubits. Finally, a ring entanglement layer is applied using CRZ gates with phases computed
        as beta times the normalized average of the block features.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must have 80 elements, but got {x.shape[0]}.")
        
        # Global DCT mixing: compute y = M_DCT * x
        y = np.dot(self.dct_matrix, x)

        # Define the fixed cyclic rotation sequence: [RY, RX, RZ]
        rotation_sequence = [qml.RY, qml.RX, qml.RZ]

        # Local rotation layer: for each qubit, apply rotations based on its block of 8 features
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]
            for idx, feature in enumerate(block):
                angle = self.alpha * feature
                rotation_gate = rotation_sequence[idx % len(rotation_sequence)]
                rotation_gate(phi=angle, wires=qubit)

        # Permutation unitary (U_perm): cyclically shift the qubits using SWAP gates
        # The desired permutation maps: qubit 0 -> qubit 1, qubit 1 -> qubit 2, ..., qubit 9 -> qubit 0.
        # This can be implemented by sequentially swapping qubit 0 with qubit (n_qubits-1), then qubit 1 with qubit (n_qubits-1), ..., up to qubit (n_qubits-1) with itself.
        # For example, for 10 qubits, perform SWAP(0, 9), then SWAP(1, 9), ..., then SWAP(8, 9).
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, self.n_qubits - 1])

        # Entanglement layer (U_ent): apply CRZ gates in a closed ring
        # For each qubit, compute the phase as beta times the average of the block's features
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]
            phase = self.beta * (np.sum(block) / self.block_size)
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=phase, wires=[qubit, next_qubit])
