import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class DualPatternRotationalEncodingWithDiagonalScalingFeatureMap(BaseFeatureMap):
    """
    Dual-Pattern Rotational Encoding with Diagonal Scaling Feature Map.

    This feature map processes an 80-dimensional input vector by dividing it into 10 subsets of 8 features,
    each assigned to a specific qubit. Before encoding, each 8-dimensional block is scaled elementwise by a fixed
    8×8 diagonal matrix D = diag(d1, d2, ..., d8) (implemented as scaling factors) to emphasize features with
    higher variability. The scaled features are then encoded into rotation angles (computed as π * (d_i * x_i))
    using two predetermined rotation sequences:

      • Sequence A (for even layers): RZ, RX, RZ, RY, RZ, RX, RY, RZ.
      • Sequence B (for odd layers):  RX, RY, RX, RZ, RY, RZ, RX, RZ.

    In each layer l, a cyclic permutation σ(l) redistributes the 8-feature blocks among qubits such that qubit j
    uses the feature block from index ((j + l) mod 10). After applying the rotations on all qubits, an all-to-all
    controlled-phase entanglement (using ControlledPhaseShift with a fixed phase) is applied to integrate global
    correlations. Over multiple layers, this design ensures that every qubit encodes a diversified mixture
    of the complete 80-dimensional feature set.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 reps: int = 3,
                 cp_angle: float = np.pi / 2,
                 scaling_factors: Optional[np.ndarray] = None,
                 normalize: bool = False) -> None:
        """
        Initialize the Dual-Pattern Rotational Encoding with Diagonal Scaling feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement. Defaults to π/2.
            scaling_factors (np.ndarray, optional): 1D array of length 8 containing the diagonal scaling factors (d1,...,d8).
                                                    If None, defaults to an array of ones.
            normalize (bool, optional): Whether to normalize input features from [0, 1] to [-1, 1].
                                        Defaults to False, assuming inputs are already normalized.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

        # Set scaling factors for the diagonal matrix D
        if scaling_factors is None:
            self.scaling_factors = np.ones(8)
        else:
            self.scaling_factors = np.array(scaling_factors, dtype=float)
            if self.scaling_factors.shape != (8,):
                raise ValueError(f"scaling_factors must be a 1D numpy array of length 8, got shape {self.scaling_factors.shape}.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual-Pattern Rotational Encoding with Diagonal Scaling feature map.

        The 80-dimensional input vector is divided into 10 subsets of 8 features. For each encoding layer l and each qubit j,
        a cyclic permutation assigns the feature block from index ((j + l) mod 10). Each feature in the block is scaled by its
        corresponding diagonal factor and then used to compute a rotation angle as π * (d * x).

        For even layers (l even), the following rotation sequence (Sequence A) is applied:
          RZ, RX, RZ, RY, RZ, RX, RY, RZ.
        For odd layers (l odd), the following sequence (Sequence B) is applied:
          RX, RY, RX, RZ, RY, RZ, RX, RZ.

        After the rotations on all qubits, an all-to-all controlled-phase entanglement layer is applied using ControlledPhaseShift
        with a fixed phase (cp_angle) between every pair of qubits.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}.")

        # Optionally normalize input features from [0, 1] to [-1, 1]
        if self.normalize:
            x_proc = 2 * x - 1
        else:
            x_proc = x

        # Define the two rotation sequences
        seq_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        seq_B = ["RX", "RY", "RX", "RZ", "RY", "RZ", "RX", "RZ"]

        # Loop over each encoding layer
        for l in range(self.reps):
            # Choose rotation sequence based on layer parity: even layers use Sequence A, odd layers use Sequence B
            rotation_sequence = seq_A if (l % 2 == 0) else seq_B
            
            # For each qubit, apply the rotations based on its assigned feature block
            for j in range(self.n_qubits):
                # Determine the feature block via cyclic permutation: block index = (j + l) mod n_qubits
                block_index = (j + l) % self.n_qubits
                start_idx = block_index * 8
                end_idx = start_idx + 8
                block_features = x_proc[start_idx:end_idx]

                # Apply the sequence of rotations to qubit j
                for m in range(8):
                    # Scale the feature by its corresponding diagonal factor and compute the rotation angle
                    angle = np.pi * (self.scaling_factors[m] * block_features[m])
                    rot_type = rotation_sequence[m]
                    if rot_type == "RZ":
                        qml.RZ(phi=angle, wires=j)
                    elif rot_type == "RX":
                        qml.RX(phi=angle, wires=j)
                    elif rot_type == "RY":
                        qml.RY(phi=angle, wires=j)
                    else:
                        raise ValueError(f"Unsupported rotation type: {rot_type}")
            
            # Apply all-to-all controlled-phase entanglement across the qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, j])
