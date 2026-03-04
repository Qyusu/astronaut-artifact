import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional
from scipy.fftpack import dct


class DCTGlobalMixingWithIntraLayerCyclicRotationShiftFeatureMap(BaseFeatureMap):
    """
    DCT Global Mixing with Intra-Layer Cyclic Rotation Shift Feature Map.

    This feature map processes an 80-dimensional normalized input as follows:
    1. The input x is transformed by an 80×80 orthonormal DCT matrix (U_DCT) to redistribute high‐variance
       components evenly across all dimensions.
    2. The transformed vector is divided into 10 contiguous blocks of 8 features each.
    3. Each block is linearly mapped via a fixed dense 8×8 matrix W (drawn from an orthogonal ensemble) to preserve
       the norm and geometric structure of the data.
    4. For each encoding layer l, a modulo-4 scheduling selects one of four fixed rotation sequences (A, B, C, D) based
       on l mod 4. Additionally, an intra-layer cyclic shift (τ(l) = l mod 8) is applied to the chosen rotation sequence,
       effectively rotating the order of the gates within the layer.
    5. A cyclic permutation of block indices is used so that for qubit j in layer l the feature block is given by
       index (j + l) mod 10, ensuring balanced exposure to the input features across layers.
    6. The mapped features y (obtained as y = W · block) are encoded by applying rotation gates with angles computed
       as π times the corresponding component of y, following the rotated sequence.
    7. Finally, an all-to-all controlled-phase entanglement layer (U_CP) is applied to couple all qubits globally.

    This design is fully non-trainable, linear, and leverages fixed norm-preserving transformations and entanglement to boost
    the quantum kernel's discriminative power.
    """
    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi/2,
                 F: Optional[np.ndarray] = None,
                 W: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the DCT Global Mixing with Intra-Layer Cyclic Rotation Shift feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement layer. Defaults to π/2.
            F (np.ndarray, optional): Fixed 80×80 DCT matrix. If None, it is generated from the DCT of the identity matrix
                                        with orthonormal normalization.
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            normalize (bool, optional): If True, scales input features from [0, 1] to [-1, 1]. Defaults to False.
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

        # Define the four base rotation sequences
        self.rot_seq_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        self.rot_seq_B = ["RX", "RZ", "RY", "RX", "RZ", "RY", "RX", "RZ"]
        self.rot_seq_C = ["RY", "RZ", "RX", "RZ", "RY", "RZ", "RX", "RZ"]
        self.rot_seq_D = ["RZ", "RY", "RZ", "RX", "RZ", "RY", "RZ", "RX"]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the DCT Global Mixing with Intra-Layer Cyclic Rotation Shift feature map.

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

        # Apply the DCT mixing: v = U_DCT · x_proc
        v = np.dot(self.F, x_proc)  # v is an 80-dimensional vector

        # Iterate over each encoding layer
        for l in range(self.reps):
            # Select the base rotation sequence according to l mod 4
            mod4 = l % 4
            if mod4 == 0:
                base_seq = self.rot_seq_A
            elif mod4 == 1:
                base_seq = self.rot_seq_B
            elif mod4 == 2:
                base_seq = self.rot_seq_C
            else:
                base_seq = self.rot_seq_D

            # Determine the intra-layer cyclic shift offset: tau(l) = l mod 8
            shift = l % 8
            # Apply cyclic shift to the base rotation sequence
            rot_seq = base_seq[shift:] + base_seq[:shift]

            # For each qubit (10 total), assign a feature block using cyclic permutation of block indices
            for j in range(self.n_qubits):
                # Block index determined by cyclic permutation: (j + l) mod 10
                block_index = (j + l) % self.n_qubits
                start_idx = block_index * 8
                end_idx = start_idx + 8
                block = v[start_idx:end_idx]

                # Apply dense mapping: y = W · block
                y = np.dot(self.W, block)

                # Apply the rotated sequence of rotation gates to qubit j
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
