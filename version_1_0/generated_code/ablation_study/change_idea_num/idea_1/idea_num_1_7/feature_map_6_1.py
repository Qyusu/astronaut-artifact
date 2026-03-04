import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class GMURFMFeatureMap(BaseFeatureMap):
    """Global Mixed Uniform Ring Feature Map (GMURFM).

    This feature map first applies a fixed global mixing layer to the 80-dimensional input vector x
    using an 80×80 orthogonal matrix M, resulting in y = Mx. This mixing ensures that every input
    feature influences each subsequent block, thereby capturing global correlations. The mixed vector
    y is then divided into 10 blocks (for a 10-qubit device), each containing 8 features. On each qubit,
    a uniform cyclic rotation sequence is applied in the order RY, RX, RZ (repeated as necessary), with
    rotation angles set to 2π times the corresponding entry in y.

    After the local rotations, a closed-loop ring entanglement layer is applied via controlled-RZ (CRZ)
    gates connecting adjacent qubits. For each qubit j, the phase for its CRZ gate is computed as
    (2π/8) multiplied by the sum of the features in the corresponding block.

    The overall circuit is given by:

        Let y = Mx, with M ∈ ℝ^(80×80) fixed and orthogonal.
        |Φ(x)⟩ = U_ent ( ⨂_(j=1)^(10) U_rot^(j) ) |0⟩^(⊗10),
        where
        U_rot^(j) = ∏_(k=1)^(8) R_G(2π · y_(8(j-1)+k))  with G chosen cyclically from {RY, RX, RZ},
        and
        U_ent = ∏_(j=1)^(10) CRZ^(j → ((j mod 10) + 1)) ((2π/8) · Σ_(k=1)^(8) y_(8(j-1)+k)).
    """

    def __init__(self, n_qubits: int = 10, global_mixing: np.ndarray = None) -> None:
        """Initialize the GMURFM feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
            global_mixing (np.ndarray, optional): A fixed 80×80 orthogonal matrix for global mixing.
                If None, a random orthogonal matrix is generated using a fixed seed for reproducibility.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) must evenly divide 80.")
        self.block_size: int = 80 // self.n_qubits  # Should be 8 for n_qubits = 10
        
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
            # Optionally, verify that the provided matrix is orthogonal
            if not np.allclose(np.dot(global_mixing.T, global_mixing), np.eye(80), atol=1e-6):
                raise ValueError("Provided global_mixing matrix is not orthogonal.")
            self.global_mixing = global_mixing

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the GMURFM feature map.
        
        This method first computes y = Mx, where M is the fixed global mixing matrix. It then partitions y
        into blocks of features (each block corresponding to a qubit) and applies a uniform cyclic sequence of
        rotations (RY, RX, RZ) on each qubit with angles set to 2π times the corresponding feature in y.
        Finally, an entanglement layer is applied using CRZ gates in a closed ring, where each gate's phase
        is determined by (2π/8) times the sum of the features in the corresponding block.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must have 80 elements, but got {x.shape[0]}.")
        
        # Global mixing: compute the mixed vector y = Mx
        y = np.dot(self.global_mixing, x)
        
        # Define the uniform cyclic rotation sequence (RY, RX, RZ)
        rotation_sequence = [qml.RY, qml.RX, qml.RZ]
        
        # Local rotation layer: For each qubit, apply the rotation gates based on its block of 8 features
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]  # Block of 8 features
            
            for idx, feature in enumerate(block):
                angle = 2 * np.pi * feature
                # Choose rotation gate in cyclic order based on index
                rotation_gate = rotation_sequence[idx % len(rotation_sequence)]
                rotation_gate(phi=angle, wires=qubit)
        
        # Entanglement layer: Apply CRZ gates in a closed-ring connecting adjacent qubits
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = y[start_idx:end_idx]
            # Compute the phase as (2π/8) * sum(block) i.e., 2π times the uniform average of the block's features
            phase = (2 * np.pi / self.block_size) * np.sum(block)
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=phase, wires=[qubit, next_qubit])
