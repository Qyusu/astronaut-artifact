import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional

# Import dct from scipy to generate a DCT matrix if needed
from scipy.fftpack import dct


class OrthogonalGlobalMixingWithQuadrupleRotationSetFeatureMap(BaseFeatureMap):
    """
    Orthogonal Global Mixing with Quadruple Rotation Set Feature Map.

    This feature map implements a non-trainable, linear encoding of an 80-dimensional input, typically produced
    via PCA. The input vector x is first transformed by a fixed 80×80 orthogonal matrix U_DCT (for instance, a
    Discrete Cosine Transform (DCT) matrix) to uniformly mix high-variance components. The resulting vector is
    then segmented into 10 blocks of 8 features each. Each block is further transformed via a fixed 8×8 dense
    mapping matrix W, chosen from a structured orthogonal ensemble to preserve geometric relationships and
    feature norms.

    Next, a layer‐dependent rotation encoding is applied using one of four predetermined rotation sequences,
    selected cyclically according to the layer index mod 4:
      - Sequence A (l mod 4 = 0): RZ, RX, RZ, RY, RZ, RX, RY, RZ
      - Sequence B (l mod 4 = 1): RX, RZ, RY, RX, RZ, RY, RX, RZ
      - Sequence C (l mod 4 = 2): RY, RZ, RX, RZ, RY, RZ, RX, RZ
      - Sequence D (l mod 4 = 3): RZ, RY, RZ, RX, RZ, RY, RZ, RX

    A cyclic permutation of block indices is applied across layers so that each qubit (of 10 qubits) receives
    a diverse subset of the 80 features. Finally, an all‐to‐all controlled-phase entanglement layer (U_CP) is
    applied to integrate global correlations.

    Optionally, a normalization step can scale inputs from [0, 1] to [-1, 1].
    """
    def __init__(
        self,
        n_qubits: int = 10,
        reps: int = 3,
        cp_angle: float = np.pi / 2,
        U_DCT: Optional[np.ndarray] = None,
        W: Optional[np.ndarray] = None,
        normalize: bool = False
    ) -> None:
        """
        Initialize the Orthogonal Global Mixing with Quadruple Rotation Set feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement. Defaults to π/2.
            U_DCT (np.ndarray, optional): Fixed 80×80 orthogonal mixing matrix. If None, a DCT matrix is generated.
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): Whether to normalize input features from [0, 1] to [-1, 1].
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

        # Initialize the global mixing matrix U_DCT (80x80)
        if U_DCT is None:
            # Generate an orthogonal DCT matrix by applying the DCT to the identity matrix (with orthonormal normalization)
            self.U_DCT = dct(np.eye(80), norm='ortho')
        else:
            self.U_DCT = np.array(U_DCT, dtype=float)
            if self.U_DCT.shape != (80, 80):
                raise ValueError(f"U_DCT must be of shape (80,80), got {self.U_DCT.shape}.")

        # Initialize the dense mapping matrix W (8x8)
        if W is None:
            rng = np.random.RandomState(0)
            Q, _ = np.linalg.qr(rng.randn(8, 8))
            self.W = Q
        else:
            self.W = np.array(W, dtype=float)
            if self.W.shape != (8, 8):
                raise ValueError(f"Projection matrix W must be of shape (8,8), got {self.W.shape}.")

        # Define the four rotation sequences
        self.rotation_sequence_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        self.rotation_sequence_B = ["RX", "RZ", "RY", "RX", "RZ", "RY", "RX", "RZ"]
        self.rotation_sequence_C = ["RY", "RZ", "RX", "RZ", "RY", "RZ", "RX", "RZ"]
        self.rotation_sequence_D = ["RZ", "RY", "RZ", "RX", "RZ", "RY", "RZ", "RX"]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Orthogonal Global Mixing with Quadruple Rotation Set feature map.

        The input x (80-dimensional) is optionally normalized, then mixed via U_DCT. The mixed vector is segmented into
        10 blocks of 8 features each. For each encoding layer l, a cyclic permutation assigns block indices to qubits;
        for qubit j the block index is given by (j + l) mod 10. The selected 8-feature block is then transformed by W
        to yield y, and a rotation sequence (selected based on l mod 4) is applied: 
          - If l mod 4 == 0: use Sequence A.
          - If l mod 4 == 1: use Sequence B.
          - If l mod 4 == 2: use Sequence C.
          - If l mod 4 == 3: use Sequence D.
        Each rotation gate is applied with an angle of π times the corresponding component of y. Finally, an
        all-to-all controlled-phase entanglement layer is applied.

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

        # Apply the global mixing: x_mixed = U_DCT * x
        x_mixed = np.dot(self.U_DCT, x_proc)  

        # Loop over each encoding layer
        for l in range(self.reps):
            # Select rotation sequence based on layer index modulo 4
            mod_val = l % 4
            if mod_val == 0:
                rotation_sequence = self.rotation_sequence_A
            elif mod_val == 1:
                rotation_sequence = self.rotation_sequence_B
            elif mod_val == 2:
                rotation_sequence = self.rotation_sequence_C
            elif mod_val == 3:
                rotation_sequence = self.rotation_sequence_D
            
            # For each qubit, assign a feature block via cyclic permutation of block indices
            for j in range(self.n_qubits):
                block_index = (j + l) % self.n_qubits  # Cyclic permutation of block indices
                start_idx = block_index * 8
                end_idx = start_idx + 8
                feature_block = x_mixed[start_idx:end_idx]

                # Transform the block using the dense mapping: y = W * feature_block
                y = np.dot(self.W, feature_block)

                # Apply the rotation gates for qubit j according to the selected rotation sequence
                for m, gate in enumerate(rotation_sequence):
                    angle = np.pi * y[m]
                    if gate == "RZ":
                        qml.RZ(phi=angle, wires=j)
                    elif gate == "RX":
                        qml.RX(phi=angle, wires=j)
                    elif gate == "RY":
                        qml.RY(phi=angle, wires=j)
                    else:
                        raise ValueError(f"Unsupported rotation gate: {gate}")
            
            # Apply an all-to-all controlled-phase entanglement layer:
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
