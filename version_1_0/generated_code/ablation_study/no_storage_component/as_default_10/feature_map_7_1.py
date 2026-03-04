import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class GlobalPermutationDualSequenceFeatureMap(BaseFeatureMap):
    """
    Global Permutation Dual-Sequence Feature Map.

    This feature map processes an 80-dimensional normalized input by first applying a fixed global permutation
    P to the input vector. This permutation ensures that high-variance PCA components are uniformly distributed
    among the qubits, reducing feature bias. The permuted vector is then divided into 10 groups of 8 features each,
    with each group assigned to a dedicated qubit. Each 8-dimensional feature block is linearly transformed via a
    fixed dense mapping matrix W (of size 8×8), derived from a structured orthogonal ensemble that preserves
    feature norms and geometric correlations.

    The transformed vector, y = W · (P · x), is then encoded using one of two predetermined rotation sequences,
    selected based on the parity of the layer index l:
      - For even layers (l even), Sequence A is used:
            RZ(π · y₁), RX(π · y₂), RZ(π · y₃), RY(π · y₄), RZ(π · y₅), RX(π · y₆), RY(π · y₇), RZ(π · y₈)
      - For odd layers (l odd), Sequence B is used:
            RX(π · y₁), RZ(π · y₂), RY(π · y₃), RX(π · y₄), RZ(π · y₅), RY(π · y₆), RX(π · y₇), RZ(π · y₈)

    Additionally, a cyclic permutation σₗ of the feature block indices is applied at each layer l, so that for
    qubit j the assigned feature block is given by index (j + l) mod 10. Finally, an all-to-all controlled-phase
    (CP) entanglement layer is applied, where ControlledPhaseShift gates with a fixed phase (default π/2) are
    placed between every distinct pair of qubits to capture global correlations.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi / 2,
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
            P (np.ndarray, optional): Fixed permutation of the 80-dimensional input, represented as a permutation vector of length 80.
                                      If None, a default permutation is generated.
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

        # Initialize the permutation P as a permutation vector of length 80
        if P is None:
            rng_P = np.random.RandomState(1)
            self.permutation = rng_P.permutation(80)
        else:
            self.permutation = np.array(P, dtype=int)
            if self.permutation.shape != (80,):
                raise ValueError(f"Permutation P must be an array of length 80, got {self.permutation.shape}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Global Permutation Dual-Sequence Feature Map.

        The process is as follows:
          1. Optionally normalize the input x from [0, 1] to [-1, 1].
          2. Apply the fixed global permutation P to x, yielding x_permuted = P · x.
          3. Divide x_permuted into 10 segments of 8 features each.
          4. For each encoding layer l, assign to qubit j the feature segment with index (j + l) mod 10.
          5. Transform the segment using the dense mapping: y = W · (feature segment).
          6. Depending on the parity of layer l, choose the rotation sequence:
             - Even layers (l even): Sequence A = [RZ, RX, RZ, RY, RZ, RX, RY, RZ]
             - Odd layers (l odd):  Sequence B = [RX, RZ, RY, RX, RZ, RY, RX, RZ]
          7. For each rotation, apply the corresponding gate on qubit j with an angle of π multiplied by the respective y
             component.
          8. After processing all qubits, apply an all-to-all controlled-phase entanglement layer using ControlledPhaseShift
             gates with phase cp_angle between every pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must have 80 features, but got {x.shape[0]}.")

        # Optionally normalize x from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Apply the global permutation: x_permuted is the rearranged vector
        x_permuted = x_proc[self.permutation]

        # Define the two rotation sequences
        rotation_sequence_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        rotation_sequence_B = ["RX", "RZ", "RY", "RX", "RZ", "RY", "RX", "RZ"]

        # Loop over each encoding layer
        for l in range(self.reps):
            # Select rotation sequence based on layer parity
            if l % 2 == 0:
                rotation_sequence = rotation_sequence_A
            else:
                rotation_sequence = rotation_sequence_B

            # For each qubit, determine the feature segment via cyclic permutation
            for j in range(self.n_qubits):
                # Cyclic permutation of feature block indices: segment_index = (j + l) mod 10
                segment_index = (j + l) % self.n_qubits
                start_idx = segment_index * 8
                end_idx = start_idx + 8
                feature_block = x_permuted[start_idx:end_idx]

                # Apply the dense projection: y = W * feature_block
                y = np.dot(self.W, feature_block)

                # Apply the rotation gates for this qubit based on the chosen sequence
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

            # Apply the all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for k in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, k])
