import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class GlobalPermutationDualSequenceFeatureMap(BaseFeatureMap):
    """
    Global Permutation Dual-Sequence Feature Map.

    This feature map processes an 80-dimensional normalized input by first applying a fixed global permutation
    P to the input vector, which redistributes high-variance PCA components uniformly among all qubit segments.
    The permuted vector is then segmented into 10 groups of 8 features each. Each group is linearly transformed
    by a fixed dense mapping matrix W (8×8), chosen from a structured orthogonal ensemble to preserve the geometric
    relationships among features. Based on the layer index, one of three fixed rotation sequences is applied:
      - Sequence A (for layers where l mod 3 = 0):
          RZ(π·y₁), RX(π·y₂), RZ(π·y₃), RY(π·y₄), RZ(π·y₅), RX(π·y₆), RY(π·y₇), RZ(π·y₈)
      - Sequence B (for layers where l mod 3 = 1):
          RX(π·y₁), RZ(π·y₂), RY(π·y₃), RX(π·y₄), RZ(π·y₅), RY(π·y₆), RX(π·y₇), RZ(π·y₈)
      - Sequence C (for layers where l mod 3 = 2):
          RY(π·y₁), RZ(π·y₂), RX(π·y₃), RY(π·y₄), RZ(π·y₅), RX(π·y₆), RZ(π·y₇), RX(π·y₈)

    Here, y = W · (P · x) for the corresponding 8-feature block and a cyclic permutation of block indices is applied
    at each layer (i.e., block index for qubit j in layer l is (j + l) mod 10). Finally, an all-to-all controlled-phase
    entanglement (U_CP) is applied using ControlledPhaseShift gates with a fixed phase to capture global correlations.
    """
    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi/2,
                 W: Optional[np.ndarray] = None,
                 P: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the Global Permutation Dual-Sequence Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement. Defaults to π/2.
            W (np.ndarray, optional): Fixed 8×8 dense mapping matrix. If None, a default orthogonal matrix is generated.
            P (np.ndarray, optional): Fixed global permutation for the 80-dimensional input. Represented as a permutation vector
                                      of length 80. If None, a default permutation is generated.
            normalize (bool, optional): If True, input features are normalized from [0, 1] to [-1, 1].
                                        Defaults to False (assuming inputs are already normalized).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

        # Initialize the dense mapping matrix W (8×8)
        if W is None:
            rng_W = np.random.RandomState(0)
            Q, _ = np.linalg.qr(rng_W.randn(8, 8))
            self.W = Q
        else:
            self.W = np.array(W, dtype=float)
            if self.W.shape != (8, 8):
                raise ValueError(f"Projection matrix W must be of shape (8,8), got {self.W.shape}.")

        # Initialize the global permutation P as a permutation vector of length 80
        if P is None:
            rng_P = np.random.RandomState(1)
            self.permutation = rng_P.permutation(80)
        else:
            self.permutation = np.array(P, dtype=int)
            if self.permutation.shape != (80,):
                raise ValueError(f"Permutation P must be an array of length 80, got {self.permutation.shape}.")

        # Define the three rotation sequences
        self.rotation_sequence_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        self.rotation_sequence_B = ["RX", "RZ", "RY", "RX", "RZ", "RY", "RX", "RZ"]
        self.rotation_sequence_C = ["RY", "RZ", "RX", "RY", "RZ", "RX", "RZ", "RX"]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Global Permutation Dual-Sequence Feature Map.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must have 80 features, but got {x.shape[0]}.")

        # Optionally normalize the input from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2*x - 1
        else:
            x_proc = x

        # Apply the global permutation P to rearrange the input vector
        x_permuted = x_proc[self.permutation]

        # The permuted vector is segmented into 10 blocks of 8 features each
        # Loop over each encoding layer
        for l in range(self.reps):
            # Select rotation sequence based on layer index modulo 3
            if l % 3 == 0:
                rotation_sequence = self.rotation_sequence_A
            elif l % 3 == 1:
                rotation_sequence = self.rotation_sequence_B
            else:
                rotation_sequence = self.rotation_sequence_C

            # For each qubit, assign a feature block using cyclic permutation of block indices
            for j in range(self.n_qubits):
                # Cyclic permutation of block indices: block index = (j + l) mod 10
                block_index = (j + l) % self.n_qubits
                start_idx = block_index * 8
                end_idx = start_idx + 8
                feature_block = x_permuted[start_idx:end_idx]

                # Apply the fixed dense mapping: y = W * feature_block
                y = np.dot(self.W, feature_block)

                # Apply the rotation gates on qubit j according to the selected rotation sequence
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

            # Apply an all-to-all controlled-phase entanglement layer: for every pair of distinct qubits
            for i in range(self.n_qubits):
                for k in range(i+1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
