import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class DGMURFMFeatureMap(BaseFeatureMap):
    """Double Global Mixing Uniform Ring Feature Map (DGMURFM).

    This feature map applies a fixed global mixing layer to an 80-dimensional PCA-reduced input x
    using an 80×80 orthogonal matrix M, yielding y = Mx. The mixed vector y is then partitioned into
    10 blocks (by default) of 8 features each, with each block assigned to one qubit. On each qubit,
    a uniform cyclic sequence of rotations (RY, RX, RZ repeated) is applied; each rotation angle is set
    to alpha multiplied by the corresponding entry of y (with alpha typically chosen as 2π).
    Next, a global mixing unitary is applied via the Quantum Fourier Transform (QFT) across the qubits,
    diffusing the locally encoded amplitudes throughout the register. Finally, a closed-loop ring entanglement
    layer is executed using CRZ gates between adjacent qubits, with each gate’s phase given by beta times
    (1/8) of the sum of the corresponding block’s features. Here, beta is a fixed scaling parameter,
    typically chosen as 2π, and alpha and beta may be calibrated based on hardware characteristics.

    The overall circuit is given by:

        Let y = Mx, with M ∈ ℝ^(80×80) fixed and orthogonal.
        |Φ(x)⟩ = U_ent · U_QFT · (⊗_(j=1)^10 U_rot^(j)) |0⟩^(⊗10),
        where
        U_rot^(j) = ∏_(k=1)^8 R_G(alpha · y_(8(j-1)+k)), with G chosen cyclically from {RY, RX, RZ},
        U_QFT = QFT on 10 qubits, and
        U_ent = ∏_(j=1)^10 CRZ^(j → (j+1 mod 10))(beta · (1/8) · Σ_(k=1)^8 y_(8(j-1)+k)).
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 2 * np.pi, beta: float = 2 * np.pi, global_mixing: np.ndarray = None) -> None:
        """Initialize the DGMURFM feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
            alpha (float, optional): Scaling factor for the rotation angles. Defaults to 2π.
            beta (float, optional): Scaling factor for the entanglement phase. Defaults to 2π.
            global_mixing (np.ndarray, optional): A fixed 80×80 orthogonal matrix for global mixing.
                If None, a random orthogonal matrix is generated using a fixed seed for reproducibility.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) must evenly divide 80.")
        self.block_size = 80 // self.n_qubits  # Should be 8 for n_qubits = 10

        self.alpha = alpha
        self.beta = beta

        # Initialize the global mixing matrix M
        if global_mixing is None:
            # Generate a fixed random 80x80 orthogonal matrix using QR decomposition
            np.random.seed(12345)  # Fixed seed for reproducibility
            random_matrix = np.random.randn(80, 80)
            q, r = np.linalg.qr(random_matrix)
            self.global_mixing = q
        else:
            if global_mixing.shape != (80, 80):
                raise ValueError(f"global_mixing matrix must be of shape (80, 80), but got {global_mixing.shape}.")
            # Optionally verify orthogonality
            if not np.allclose(np.dot(global_mixing.T, global_mixing), np.eye(80), atol=1e-6):
                raise ValueError("Provided global_mixing matrix is not orthogonal.")
            self.global_mixing = global_mixing

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the DGMURFM feature map.

        This method applies a global mixing transformation y = Mx to the input x, partitions y into blocks,
        and encodes each block onto a qubit using a fixed cyclic sequence of rotations. A QFT is then applied
        across all qubits, followed by a ring entanglement layer using CRZ gates with phases determined by the
        block sums scaled by beta.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must have 80 elements, but got {x.shape[0]}.")

        # Global mixing: compute the mixed vector y = Mx (suppressing numerical warnings)
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            y = np.dot(self.global_mixing, x)

        # Define the uniform cyclic rotation sequence: RY, RX, RZ
        rotation_sequence = [qml.RY, qml.RX, qml.RZ]

        # Local rotation layer: apply rotations on each qubit based on its block of features
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]

            for idx, feature in enumerate(block):
                angle = self.alpha * feature
                rotation_gate = rotation_sequence[idx % len(rotation_sequence)]
                # Call the rotation gate with the angle as a positional argument
                rotation_gate(angle, wires=qubit)

        # Global mixing unitary: apply QFT on all qubits by explicitly specifying the wires
        qml.QFT(wires=list(range(self.n_qubits)))

        # Entanglement layer: apply CRZ gates in a closed-ring configuration
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]
            # Compute phase = beta * (average of block) = beta * (sum(block)/block_size)
            phase = self.beta * (np.sum(block) / self.block_size)
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=phase, wires=[qubit, next_qubit])
