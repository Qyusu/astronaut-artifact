import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional
from scipy.fftpack import dct


class FourierGlobalMixingWithTripleRotationEnsembleAndConstantPhaseShiftFeatureMap(BaseFeatureMap):
    """
    Fourier Global Mixing with Triple Rotation Ensemble and Constant Phase Shift Feature Map.

    This feature map implements a non-trainable, linear encoding of an 80-dimensional normalized input.
    The input vector x is first transformed via a fixed 80×80 Fourier-based orthogonal matrix F (obtained here using a
    Discrete Cosine Transform with orthonormal normalization) to thoroughly mix high-variance components.
    The resulting vector is segmented into 10 blocks of 8 features each. Each block is then transformed by a fixed
    dense 8×8 mapping matrix W, selected from a structured orthogonal ensemble in order to preserve geometric
    relationships and feature norms.

    For rotation encoding, three fixed rotation sequences are pre-defined and scheduled cyclically according to the
    layer index l modulo 3:
      - Sequence A (for l mod 3 = 0):
            RZ(π·y₁), RX(π·y₂), RZ(π·y₃), RY(π·y₄), RZ(π·y₅), RX(π·y₆), RY(π·y₇), RZ(π·y₈), then a constant RZ(π/4)
      - Sequence B (for l mod 3 = 1):
            RX(π·y₁), RZ(π·y₂), RY(π·y₃), RX(π·y₄), RZ(π·y₅), RY(π·y₆), RX(π·y₇), RZ(π·y₈), then RZ(π/4)
      - Sequence C (for l mod 3 = 2):
            RY(π·y₁), RZ(π·y₂), RX(π·y₃), RZ(π·y₄), RY(π·y₅), RZ(π·y₆), RX(π·y₇), RZ(π·y₈), then RZ(π/4)
    In these sequences, y = W · (F · x) for the corresponding 8-feature block. A cyclic permutation of block indices is
    applied at each layer l (block index for qubit j is (j+l) mod 10) so that each qubit eventually processes a
    balanced mixture of features. Finally, an all-to-all controlled-phase entanglement layer (using ControlledPhaseShift
    gates with a constant phase shift) is applied to couple all qubits globally.
    """
    
    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi / 2,
                 F: Optional[np.ndarray] = None,
                 W: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the Fourier Global Mixing with Triple Rotation Ensemble and Constant Phase Shift feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers (L). Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer. Defaults to π/2.
            F (np.ndarray, optional): Fixed 80×80 Fourier-based orthogonal matrix. If None, it is generated via a DCT
                                      of the identity matrix (with orthonormal normalization).
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): If True, input features are scaled from [0, 1] to [-1, 1].
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize
        
        # Initialize the Fourier-based mixing matrix F (80×80)
        if F is None:
            # Using DCT as a Fourier-based orthogonal transform
            self.F = dct(np.eye(80), norm='ortho')
        else:
            self.F = np.array(F, dtype=float)
            if self.F.shape != (80, 80):
                raise ValueError(f"Fourier matrix F must be of shape (80,80), got {self.F.shape}.")

        # Initialize the dense mapping matrix W (8×8)
        if W is None:
            rng = np.random.RandomState(0)
            Q, _ = np.linalg.qr(rng.randn(8, 8))
            self.W = Q
        else:
            self.W = np.array(W, dtype=float)
            if self.W.shape != (8, 8):
                raise ValueError(f"Dense projection matrix W must be of shape (8,8), got {self.W.shape}.")
        
        # Define the three rotation sequences (each for 8 dynamic rotations)
        self.rot_seq_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        self.rot_seq_B = ["RX", "RZ", "RY", "RX", "RZ", "RY", "RX", "RZ"]
        self.rot_seq_C = ["RY", "RZ", "RX", "RZ", "RY", "RZ", "RX", "RZ"]
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Fourier Global Mixing with Triple Rotation Ensemble and Constant Phase Shift feature map.

        The input x (an 80-dimensional vector) is optionally normalized, then transformed via the Fourier-based mixing matrix F.
        The resulting vector is segmented into 10 blocks of 8 features each. For each encoding layer l, a cyclic permutation of
        block indices is applied (block index for qubit j is (j + l) mod 10). The selected block is further processed via the
        dense mapping matrix W to yield y, and a rotation sequence is applied based on l mod 3:
          - If l mod 3 = 0, use Sequence A.
          - If l mod 3 = 1, use Sequence B.
          - If l mod 3 = 2, use Sequence C.
        In each case, for each qubit the 8 rotation gates are applied with angles computed as π * y[i], followed by an
        additional constant phase shift RZ(π/4). Finally, an all-to-all controlled-phase entanglement layer is applied.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must have 80 features, but got {x.shape[0]}.")

        # Optionally normalize the input features
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Apply the Fourier-based mixing: x_transformed = F * x_proc
        x_transformed = np.dot(self.F, x_proc)

        # Each block has 8 features; there are 10 blocks in total
        for l in range(self.reps):
            # Determine the rotation sequence based on layer index modulo 3
            if l % 3 == 0:
                rot_seq = self.rot_seq_A
            elif l % 3 == 1:
                rot_seq = self.rot_seq_B
            else:
                rot_seq = self.rot_seq_C
            
            # For each qubit, assign a feature block via cyclic permutation of block indices
            for j in range(self.n_qubits):
                block_index = (j + l) % self.n_qubits
                start_idx = block_index * 8
                end_idx = start_idx + 8
                feature_block = x_transformed[start_idx:end_idx]

                # Apply dense mapping: y = W * feature_block
                y = np.dot(self.W, feature_block)

                # Apply the rotation gates according to the selected rotation sequence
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
                
                # Apply the constant phase shift RZ(π/4)
                qml.RZ(phi=np.pi/4, wires=j)
            
            # Apply an all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
