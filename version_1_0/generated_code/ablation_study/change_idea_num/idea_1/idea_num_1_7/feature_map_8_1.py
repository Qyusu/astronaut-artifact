import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class PEGMURFMFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Global Mixing Uniform Ring Feature Map (PEGM-URFM).

    This feature map first applies a fixed global mixing layer to the 80-dimensional input x using an
    80×80 orthogonal matrix M (for instance, a normalized Hadamard matrix) to produce y = Mx. The mixed
    vector y is then partitioned into 10 blocks of 8 features each, with each block assigned to a distinct
    qubit. On each qubit, a fixed cyclic sequence of rotations is applied in the order RY, RX, RZ (repeated
    as necessary), where each rotation angle is determined by multiplying the corresponding feature by a
    fixed constant alpha (e.g., α = 2π).

    After the local rotations, a permutation unitary U_perm is applied that cyclically shifts the qubits.
    In our implementation, U_perm is realized by a sequence of SWAP gates that effectively maps:
      qubit 0 → qubit 1, qubit 1 → qubit 2, …, and qubit 9 → qubit 0.

    Finally, a closed-loop ring entanglement layer U_ent is executed via controlled-RZ (CRZ) gates. For each
    qubit j, the phase for the CRZ gate (applied between qubit j and qubit (j+1) mod 10) is computed as
      β · (1/8) · (sum of the 8 features in block j),
    where β is a fixed scaling parameter.

    Overall, the circuit is given by:

      Let y = Mx, with M ∈ ℝ^(80×80) fixed and orthogonal.
      |Φ(x)⟩ = U_ent · U_perm · (⊗_(j=1)^10 U_rot^(j)) |0⟩^(⊗10),

      where
      U_rot^(j) = ∏_(k=1)^8 R_G(α · y_(8(j-1)+k)), with G chosen cyclically from {RY, RX, RZ}.

    The parameters α and β are fixed and can be calibrated based on hardware characteristics.
    """
    
    def __init__(self, n_qubits: int = 10, alpha: float = 2 * np.pi, beta: float = 2 * np.pi, global_mixing: np.ndarray = None) -> None:
        """Initialize the PEGM-URFM feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
            alpha (float, optional): Scaling factor for rotation angles. Defaults to 2π.
            beta (float, optional): Scaling factor for entanglement phases. Defaults to 2π.
            global_mixing (np.ndarray, optional): An 80×80 fixed orthogonal matrix for global mixing.
                If None, a random orthogonal matrix is generated using a fixed seed for reproducibility.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) must evenly divide 80.")
        self.block_size = 80 // self.n_qubits  # Each block has 8 features when n_qubits = 10

        self.alpha = alpha
        self.beta = beta

        # Initialize the global mixing matrix M
        if global_mixing is None:
            # Generate a fixed random 80×80 orthogonal matrix using QR decomposition
            np.random.seed(12345)  # Fixed seed for reproducibility
            random_matrix = np.random.randn(80, 80)
            q, _ = np.linalg.qr(random_matrix)
            self.global_mixing = q
        else:
            if global_mixing.shape != (80, 80):
                raise ValueError(f"global_mixing matrix must be of shape (80, 80), but got {global_mixing.shape}.")
            # Optionally verify orthogonality
            if not np.allclose(np.dot(global_mixing.T, global_mixing), np.eye(80), atol=1e-6):
                raise ValueError("Provided global_mixing matrix is not orthogonal.")
            self.global_mixing = global_mixing

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the PEGM-URFM feature map.
        
        This method first computes y = Mx, where M is the fixed global mixing matrix. The mixed vector y is
        partitioned into blocks, and on each qubit a fixed cyclic sequence of rotations (RY, RX, RZ) is applied
        with rotation angles set to alpha times the corresponding entry in y. Next, a permutation unitary is
        implemented via a series of SWAP gates that cyclically shift the 10 qubits. Finally, an entanglement layer
        is applied using CRZ gates in a closed ring, with each gate's phase computed as beta times the average
        of the features in the corresponding block.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must have 80 elements, but got {x.shape[0]}.")
        
        # Global mixing: compute the mixed vector y = Mx
        y = np.dot(self.global_mixing, x)
        
        # Define the uniform cyclic rotation sequence: RY, RX, RZ
        rotation_sequence = [qml.RY, qml.RX, qml.RZ]
        
        # Local rotation layer: apply rotations on each qubit using its block of 8 features
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]
            
            # Apply the fixed cyclic rotations
            for idx, feature in enumerate(block):
                angle = self.alpha * feature
                rotation_gate = rotation_sequence[idx % len(rotation_sequence)]
                rotation_gate(phi=angle, wires=qubit)
        
        # Permutation unitary: cyclically shift the qubits via a sequence of SWAP gates
        # This sequence shifts: qubit 0 -> qubit 1, qubit 1 -> qubit 2, …, qubit (n_qubits-1) -> qubit 0
        for i in range(self.n_qubits - 1, 0, -1):
            qml.SWAP(wires=[i - 1, i])
        
        # Entanglement layer: apply CRZ gates in a closed-ring configuration
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]
            # Compute the phase as beta times the average of the block's features
            phase = self.beta * (np.sum(block) / self.block_size)
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=phase, wires=[qubit, next_qubit])
