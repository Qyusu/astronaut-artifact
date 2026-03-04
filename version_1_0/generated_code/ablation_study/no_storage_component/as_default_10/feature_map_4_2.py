import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class TriplePatternRotationalGateMapWithDiagonalPreScalingFeatureMap(BaseFeatureMap):
    """
    Triple-Pattern Rotational Gate Map with Diagonal Pre-Scaling Feature Map.

    This feature map takes an 80-dimensional normalized input and divides it into 10 blocks of 8 features, one block per qubit.
    Each block is first pre-scaled elementwise by a fixed diagonal matrix E = diag(e1, e2, ..., e8), where the scaling factors
    can be derived from classical normalization (e.g., using variances from PCA). The scaled features for each block are then used to
    compute rotation angles as: angle = π*(e_i * x_i) for each feature.

    Three predetermined rotation sequences are defined:
      Sequence A: RZ, RX, RZ, RY, RZ, RX, RY, RZ
      Sequence B: RX, RZ, RY, RZ, RX, RZ, RY, RX
      Sequence C: RY, RZ, RX, RZ, RY, RZ, RX, RY

    A layer-dependent function ρ(l) selects one of these sequences in a cyclic round-robin manner (A for l mod 3 = 0,
    B for l mod 3 = 1, and C for l mod 3 = 2). Also, a cyclic permutation function σ(l) reassigns the 8-feature blocks
    among the 10 qubits such that each qubit eventually encodes information from the entire feature set.

    After these rotations, an all-to-all controlled-phase entanglement layer (U_CP) is applied using a fixed phase angle,
    which integrates inter-qubit correlations.
    """

    def __init__(
        self,
        n_qubits: int = 10,
        reps: int = 3,
        cp_angle: float = np.pi / 2,
        scaling_factors: Optional[np.ndarray] = None,
        normalize: bool = False
    ) -> None:
        """
        Initialize the Triple-Pattern Rotational Gate Map with Diagonal Pre-Scaling feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            cp_angle (float, optional): Phase angle for the all-to-all controlled-phase entanglement gate. Defaults to π/2.
            scaling_factors (np.ndarray, optional): 1D array of length 8 representing the diagonal scaling factors (e1, ..., e8).
                                                    If None, defaults to an array of ones.
            normalize (bool, optional): If True, normalize input features from [0, 1] to [-1, 1]. Defaults to False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.cp_angle = cp_angle
        self.normalize = normalize

        # Set the diagonal scaling factors
        if scaling_factors is None:
            self.scaling_factors = np.ones(8)
        else:
            self.scaling_factors = np.array(scaling_factors, dtype=float)
            if self.scaling_factors.shape != (8,):
                raise ValueError(f"scaling_factors must be a 1D numpy array of length 8, got {self.scaling_factors.shape}.")

        # Define the three rotation sequences
        self.seq_A = ["RZ", "RX", "RZ", "RY", "RZ", "RX", "RY", "RZ"]
        self.seq_B = ["RX", "RZ", "RY", "RZ", "RX", "RZ", "RY", "RX"]
        self.seq_C = ["RY", "RZ", "RX", "RZ", "RY", "RZ", "RX", "RY"]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Triple-Pattern Rotational Gate Map with Diagonal Pre-Scaling.

        The 80-dimensional input vector is split into 10 blocks of 8 features. For each layer l and for each qubit j:
          - A cyclic permutation σ(l) assigns the feature block from index ((j + l) mod 10).
          - The block is pre-scaled elementwise using the scaling factors (diagonal matrix E).
          - A layer-dependent rotation sequence is chosen cyclically among three patterns (A, B, C).
          - Each rotation in the selected sequence is applied with an angle computed as π*(e_i * x_i), where e_i is
            the corresponding scaling factor and x_i the feature value.
          - Finally, an all-to-all controlled-phase entanglement layer is applied using ControlledPhaseShift gates
            with phase cp_angle between every pair of qubits.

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

        # Loop over each encoding layer
        for l in range(self.reps):
            # Select the rotation sequence cyclically: A, B, C
            if l % 3 == 0:
                rotation_sequence = self.seq_A
            elif l % 3 == 1:
                rotation_sequence = self.seq_B
            else:
                rotation_sequence = self.seq_C
            
            # For each qubit, apply the rotations based on its assigned feature block
            for j in range(self.n_qubits):
                # Determine the feature block index via cyclic permutation: block_index = (j + l) mod n_qubits
                block_index = (j + l) % self.n_qubits
                start_idx = block_index * 8
                end_idx = start_idx + 8
                block_features = x_proc[start_idx:end_idx]
                
                # Apply the rotation sequence on qubit j
                for m in range(8):
                    # Compute the rotation angle: π * (e_m * x_m)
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
            
            # Apply an all-to-all controlled-phase entanglement layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, j])
