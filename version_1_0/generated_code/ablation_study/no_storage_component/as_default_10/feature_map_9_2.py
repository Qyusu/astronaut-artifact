import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional
from scipy.fftpack import dct


class ScaledFourierMixingWithTripleRotationEnsembleNoPhaseShiftFeatureMap(BaseFeatureMap):
    """
    Scaled Fourier Mixing with Triple Rotation Ensemble (No Extra Phase Shift) Feature Map.

    This feature map implements a fully linear, non-trainable encoding of an 80-dimensional, PCA-reduced input vector.
    The input x is first globally mixed by an 80×80 fixed Fourier-based orthogonal matrix F (constructed here using a
    Discrete Cosine Transform (DCT) with orthonormal normalization). The output of F is then scaled by a constant α
    (commonly set to 1/√80) to stabilize the numerical range. Optionally, the input can be normalized from [0, 1] to [-1, 1].
    The scaled and mixed vector is partitioned into 10 contiguous blocks of 8 features each. Each block is then mapped
    by a fixed dense 8×8 matrix W, chosen from a structured orthogonal ensemble to preserve both the norm and the
    geometric relationships of the features.

    The encoded features are then used to drive rotation gates according to one of three predetermined rotation sequences,
    selected cyclically according to the layer index l modulo 3 as follows:
      - Sequence A (if l mod 3 = 0):
            RZ(π·y₁), RX(π·y₂), RZ(π·y₃), RY(π·y₄), RZ(π·y₅), RX(π·y₆), RY(π·y₇), RZ(π·y₈)
      - Sequence B (if l mod 3 = 1):
            RX(π·y₁), RZ(π·y₂), RY(π·y₃), RX(π·y₄), RZ(π·y₅), RY(π·y₆), RX(π·y₇), RZ(π·y₈)
      - Sequence C (if l mod 3 = 2):
            RY(π·y₁), RZ(π·y₂), RX(π·y₃), RZ(π·y₄), RY(π·y₅), RZ(π·y₆), RX(π·y₇), RZ(π·y₈)
    where y = W · (α F x) for the corresponding 8-feature block.

    A cyclic permutation of block indices is applied in each layer (i.e., the block assigned to qubit j in layer l
    is selected as block index (j + l) mod 10) so that every qubit eventually processes a balanced mixture of features.
    Finally, an all-to-all controlled-phase entanglement layer (using ControlledPhaseShift gates with a fixed phase
    cp_angle) couples all qubits globally. No extra constant phase shift is appended to the rotation sequence.
    """

    def __init__(
        self,
        n_qubits: int = 10,
        reps: int = 3,
        cp_angle: float = np.pi/2,
        alpha: float = 1/np.sqrt(80),
        F: Optional[np.ndarray] = None,
        W: Optional[np.ndarray] = None,
        normalize: bool = False
    ) -> None:
        """
        Initialize the Scaled Fourier Mixing with Triple Rotation Ensemble (No Extra Phase Shift) feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer. Defaults to π/2.
            alpha (float, optional): Scaling constant applied after the Fourier transform. Defaults to 1/√80.
            F (np.ndarray, optional): Fixed 80×80 Fourier-based mixing matrix. If None, it is generated using a DCT on the identity.
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): If True, the input features are scaled from [0, 1] to [-1, 1].
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.alpha = alpha
        self.normalize = normalize

        # Initialize the Fourier-based mixing matrix F (80×80)
        if F is None:
            # Generate a DCT matrix from the identity matrix with orthonormal normalization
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

        # Define the three rotation sequences (for 8 dynamic rotations each)
        self.rot_seq_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        self.rot_seq_B = ["RX", "RZ", "RY", "RX", "RZ", "RY", "RX", "RZ"]
        self.rot_seq_C = ["RY", "RZ", "RX", "RZ", "RY", "RZ", "RX", "RZ"]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Scaled Fourier Mixing with Triple Rotation Ensemble (No Extra Phase Shift) feature map.

        The process is as follows:
          1. Optionally normalize the input x from [0, 1] to [-1, 1].
          2. Compute the mixed vector: x_mixed = α · (F · x).
          3. Partition x_mixed into 10 contiguous blocks of 8 features each.
          4. For each encoding layer l (0 ≤ l < reps):
             a. For each qubit j (0 ≤ j < 10), select the block with index (j + l) mod 10.
             b. Compute y = W · (selected block).
             c. Choose the rotation sequence based on l mod 3:
                - Sequence A if l mod 3 = 0
                - Sequence B if l mod 3 = 1
                - Sequence C if l mod 3 = 2
             d. For each of the 8 gates in the chosen sequence, apply the gate on qubit j with angle = π · y[i].
          5. After processing all qubits in the layer, apply an all-to-all controlled-phase entanglement layer
             using ControlledPhaseShift gates with phase cp_angle between every distinct pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must have 80 features, but got {x.shape[0]}")

        # Normalize input if required
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Compute the scaled Fourier mixing: x_mixed = α * (F · x_proc)
        x_mixed = self.alpha * np.dot(self.F, x_proc)

        # Process each encoding layer
        for l in range(self.reps):
            # Select the rotation sequence based on layer index modulo 3
            if l % 3 == 0:
                rot_seq = self.rot_seq_A
            elif l % 3 == 1:
                rot_seq = self.rot_seq_B
            else:
                rot_seq = self.rot_seq_C
            
            # For each qubit, assign a feature block via cyclic permutation
            for j in range(self.n_qubits):
                # Determine the block index using cyclic permutation: (j + l) mod 10
                block_index = (j + l) % self.n_qubits
                start_idx = block_index * 8
                end_idx = start_idx + 8
                block = x_mixed[start_idx:end_idx]

                # Apply the fixed dense mapping: y = W · block
                y = np.dot(self.W, block)

                # Apply the rotation gates on qubit j according to the selected rotation sequence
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
            
            # Apply the all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
