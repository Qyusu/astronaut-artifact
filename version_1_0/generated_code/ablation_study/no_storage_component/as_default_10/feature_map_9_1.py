import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional
from scipy.fftpack import dct


class DCTGlobalMixingWithQuadrupleRotationSetNoPhaseShiftFeatureMap(BaseFeatureMap):
    """
    DCT Global Mixing with Quadruple Rotation Set (No Phase Shift) Feature Map.

    This feature map performs a non-trainable, linear encoding of an 80-dimensional, PCA-reduced input vector.
    The input x is first transformed by a fixed 80×80 DCT matrix (U_DCT), which uniformly mixes high-variance
    components across the feature space. Optionally, the DCT output can be normalized.
    The resulting vector is segmented into 10 blocks of 8 features each. Each block is then mapped via a fixed
    dense 8×8 matrix W (derived from an orthogonal ensemble) to preserve geometric relationships and feature norms.

    For rotation encoding, four predetermined rotation sequences are scheduled cyclically according to the layer index
    modulo 4:
      - Sequence A (l mod 4 = 0): RZ, RX, RZ, RY, RZ, RX, RY, RZ
      - Sequence B (l mod 4 = 1): RX, RZ, RY, RX, RZ, RY, RX, RZ
      - Sequence C (l mod 4 = 2): RY, RZ, RX, RZ, RY, RZ, RX, RZ
      - Sequence D (l mod 4 = 3): RZ, RY, RX, RZ, RY, RX, RZ, RX

    A cyclic permutation operator σ_l reassigns block indices across layers (block index for qubit j is (j + l) mod 10),
    ensuring each qubit eventually processes a diverse subset of the 80 features. Finally, an all-to-all
    controlled-phase entanglement layer (U_CP) is applied to couple all qubits globally.
    Note that no additional constant phase shift is applied in the rotation encoding.
    """
    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi / 2,
                 F: Optional[np.ndarray] = None,
                 W: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the DCT Global Mixing with Quadruple Rotation Set (No Phase Shift) feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer. Defaults to π/2.
            F (np.ndarray, optional): Fixed 80×80 DCT matrix. If None, it is generated using the DCT of the identity matrix
                                      with orthonormal normalization.
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): If True, scales the input from [0, 1] to [-1, 1] before applying the DCT.
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

        # Initialize the DCT mixing matrix F (80×80)
        if F is None:
            self.F = dct(np.eye(80), norm='ortho')
        else:
            self.F = np.array(F, dtype=float)
            if self.F.shape != (80, 80):
                raise ValueError(f"Fourier (DCT) matrix F must be of shape (80,80), got {self.F.shape}.")

        # Initialize the dense mapping matrix W (8×8)
        if W is None:
            rng = np.random.RandomState(0)
            Q, _ = np.linalg.qr(rng.randn(8, 8))
            self.W = Q
        else:
            self.W = np.array(W, dtype=float)
            if self.W.shape != (8, 8):
                raise ValueError(f"Dense mapping matrix W must be of shape (8,8), got {self.W.shape}.")

        # Define the four rotation sequences
        self.rot_seq_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        self.rot_seq_B = ["RX", "RZ", "RY", "RX", "RZ", "RY", "RX", "RZ"]
        self.rot_seq_C = ["RY", "RZ", "RX", "RZ", "RY", "RZ", "RX", "RZ"]
        self.rot_seq_D = ["RZ", "RY", "RX", "RZ", "RY", "RX", "RZ", "RX"]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the DCT Global Mixing with Quadruple Rotation Set (No Phase Shift) feature map.

        The 80-dimensional input x is optionally normalized, then transformed via the DCT matrix F.
        The transformed vector is partitioned into 10 blocks of 8 features each. For each encoding layer l:
          - A cyclic permutation assigns to qubit j the block at index (j + l) mod 10.
          - The block is mapped via the dense matrix W to produce y.
          - A rotation sequence is selected based on l mod 4:
              Sequence A if l mod 4 = 0
              Sequence B if l mod 4 = 1
              Sequence C if l mod 4 = 2
              Sequence D if l mod 4 = 3
          - For each rotation in the sequence, the corresponding gate is applied with angle π * y_i.
        Finally, an all-to-all controlled-phase entanglement layer is added using ControlledPhaseShift gates with phase cp_angle.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must have 80 features, but got {x.shape[0]}.")

        # Optionally normalize the input from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Apply the DCT mixing: x_transformed = F * x_proc
        x_transformed = np.dot(self.F, x_proc)

        # Process over each encoding layer
        for l in range(self.reps):
            # Select rotation sequence based on layer index modulo 4
            mod_val = l % 4
            if mod_val == 0:
                rot_seq = self.rot_seq_A
            elif mod_val == 1:
                rot_seq = self.rot_seq_B
            elif mod_val == 2:
                rot_seq = self.rot_seq_C
            else:
                rot_seq = self.rot_seq_D
            
            # For each qubit, assign a feature block using cyclic permutation of block indices
            for j in range(self.n_qubits):
                block_index = (j + l) % self.n_qubits
                start_idx = block_index * 8
                end_idx = start_idx + 8
                block = x_transformed[start_idx:end_idx]
                
                # Apply the dense mapping: y = W * block
                y = np.dot(self.W, block)
                
                # Apply the rotation gates for qubit j according to the selected sequence
                for m, gate in enumerate(rot_seq):
                    angle = np.pi * y[m]
                    if gate == "RZ":
                        qml.RZ(phi=angle, wires=j)
                    elif gate == "RX":
                        qml.RX(phi=angle, wires=j)
                    elif gate == "RY":
                        qml.RY(phi=angle, wires=j)
                    else:
                        raise ValueError(f"Unsupported rotation gate: {gate}")
            
            # Apply an all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
