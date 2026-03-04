import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional
from scipy.fftpack import dct


class DCTGlobalMixingWithQuadrupleRotationSetFeatureMap(BaseFeatureMap):
    """
    DCT Global Mixing with Quadruple Rotation Set Feature Map.

    This feature map processes an 80-dimensional normalized input by first applying a fixed 80×80 DCT matrix (U_DCT)
    to robustly mix and redistribute high-variance components. The resulting vector is then split into 10 segments of 8 features
    each. Every segment is linearly transformed by a fixed dense 8×8 matrix W (drawn from an orthogonal ensemble) to
    preserve both vector norms and the intrinsic geometric relationships of the features.

    In each layer l of the circuit, a predetermined rotation encoding is applied using one of four fixed rotation sequences,
    selected cyclically according to the layer index modulo 4:
      - Sequence A (if l mod 4 = 0): RZ(π·y₁), RX(π·y₂), RZ(π·y₃), RY(π·y₄), RZ(π·y₅), RX(π·y₆), RY(π·y₇), RZ(π·y₈)
      - Sequence B (if l mod 4 = 1): RX(π·y₁), RZ(π·y₂), RY(π·y₃), RX(π·y₄), RZ(π·y₅), RY(π·y₆), RX(π·y₇), RZ(π·y₈)
      - Sequence C (if l mod 4 = 2): RY(π·y₁), RZ(π·y₂), RX(π·y₃), RZ(π·y₄), RY(π·y₅), RZ(π·y₆), RX(π·y₇), RZ(π·y₈)
      - Sequence D (if l mod 4 = 3): RZ(π·y₁), RY(π·y₂), RZ(π·y₃), RX(π·y₄), RZ(π·y₅), RY(π·y₆), RZ(π·y₇), RX(π·y₈)
    where y = W · (U_DCT · x) for the corresponding 8-feature block. A cyclic permutation of block indices is applied at each
    layer (with block index for qubit j given by (j + l) mod 10) so that each qubit eventually processes a balanced mixture
    of the 80 features. Finally, an all-to-all controlled-phase entanglement layer (denoted U_CP) couples all qubits globally.

    This design is fully linear and non-trainable, with fixed norm-preserving transformations and entanglement to boost the
    kernel's discriminative power.
    """
    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi/2,
                 F: Optional[np.ndarray] = None,
                 W: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the DCT Global Mixing with Quadruple Rotation Set feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer. Defaults to π/2.
            F (np.ndarray, optional): Fixed 80×80 DCT matrix. If None, it is generated using the DCT of the identity
                                        matrix with orthonormal normalization.
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): If True, input features are scaled from [0, 1] to [-1, 1].
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

        # Initialize the 80×80 DCT mixing matrix F
        if F is None:
            self.F = dct(np.eye(80), norm='ortho')
        else:
            self.F = np.array(F, dtype=float)
            if self.F.shape != (80, 80):
                raise ValueError(f"Matrix F must be of shape (80,80), got {self.F.shape}.")

        # Initialize the dense mapping matrix W (8×8)
        if W is None:
            rng = np.random.RandomState(0)
            Q, _ = np.linalg.qr(rng.randn(8, 8))
            self.W = Q
        else:
            self.W = np.array(W, dtype=float)
            if self.W.shape != (8, 8):
                raise ValueError(f"Matrix W must be of shape (8,8), got {self.W.shape}.")

        # Define the four rotation sequences
        self.rot_seq_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        self.rot_seq_B = ["RX", "RZ", "RY", "RX", "RZ", "RY", "RX", "RZ"]
        self.rot_seq_C = ["RY", "RZ", "RX", "RZ", "RY", "RZ", "RX", "RZ"]
        self.rot_seq_D = ["RZ", "RY", "RZ", "RX", "RZ", "RY", "RZ", "RX"]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the DCT Global Mixing with Quadruple Rotation Set feature map.

        The procedure is as follows:
            1. Optionally normalize the input x (from [0, 1] to [-1, 1]).
            2. Compute the mixed vector: v = U_DCT · x.
            3. Partition v into 10 contiguous blocks of 8 features each.
            4. For each encoding layer l (0 ≤ l < reps):
                 a. For each qubit j (0 ≤ j < 10), select the feature block with index (j + l) mod 10.
                 b. Compute y = W · (selected block).
                 c. Select the rotation sequence based on l mod 4:
                        Sequence A if l mod 4 = 0,
                        Sequence B if l mod 4 = 1,
                        Sequence C if l mod 4 = 2,
                        Sequence D if l mod 4 = 3.
                 d. Apply the rotation gates on qubit j using the chosen sequence, with rotation angles set to π·y_i (for i = 1,...,8).
            5. After processing all qubits in layer l, apply an all-to-all controlled-phase entanglement layer using ControlledPhaseShift
               gates with phase cp_angle between every distinct pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must have 80 features, but got {x.shape[0]}.")

        # Optionally normalize the input
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Compute the mixed vector
        v = np.dot(self.F, x_proc)  # v is 80-dimensional

        # Loop over each encoding layer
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

            # For each qubit, assign a feature block via cyclic permutation
            for j in range(self.n_qubits):
                block_index = (j + l) % self.n_qubits  # Cyclic permutation of block indices
                start_idx = block_index * 8
                end_idx = start_idx + 8
                block = v[start_idx:end_idx]

                # Apply the dense mapping
                y = np.dot(self.W, block)

                # Apply the rotation gates for qubit j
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
