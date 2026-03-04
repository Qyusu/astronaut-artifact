import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, Union


class CyclicProjectedRotationalMappingFeatureMap(BaseFeatureMap):
    """
    Cyclic Projected Rotational Mapping with Alternating Hybrid Entanglement feature map.

    In this feature map, the normalized 80-dimensional input vector is first re-normalized (if needed) and divided
    into 10 groups of 8 features, each associated with one qubit. A fixed 3×8 projection matrix B is used to compute
    three rotation angles from each feature group. For each layer l and qubit j, a cyclic permutation reassigns the
    feature groups such that qubit j receives the subset from group (j + l) mod 10. The computed rotation angles
    (multiplied by π) are then applied sequentially as RZ, RX, and RY rotations. 

    Following the rotations, an entanglement block is applied that alternates between local (nearest-neighbor ring-based
    controlled-phase) entanglement for even layers and global (all-to-all controlled-phase) entanglement for odd layers.
    This alternating entanglement strategy is designed to capture both fine and coarse-grained correlations, thus
    enhancing the robustness of the quantum feature map on NISQ devices.
    """

    def __init__(
        self,
        n_qubits: int = 10,
        reps: int = 3,
        normalize: bool = True,
        projection_matrices: Optional[Union[np.ndarray, list]] = None
    ) -> None:
        """
        Initialize the Cyclic Projected Rotational Mapping feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 3.
            normalize (bool, optional): Whether to normalize input features from [0, 1] to [-1, 1]. Defaults to True.
            projection_matrices (np.ndarray or list, optional): Either a single fixed 3×8 projection matrix or a list of such
                matrices (one per layer). If None, a default projection matrix is used for all layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.normalize: bool = normalize

        # Process the projection matrices
        # Each projection matrix must be of shape (3, 8) corresponding to the three rotations (RZ, RX, RY).
        if projection_matrices is None:
            default_matrix = np.array([
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 2, 3, 4, 5, 6, 7, 8],
                [8, 7, 6, 5, 4, 3, 2, 1]
            ], dtype=float) / 8.0
            self.projection_matrices = [default_matrix.copy() for _ in range(reps)]
        elif isinstance(projection_matrices, np.ndarray):
            if projection_matrices.shape != (3, 8):
                raise ValueError(f"Projection matrix must be of shape (3,8), got {projection_matrices.shape}.")
            self.projection_matrices = [projection_matrices.copy() for _ in range(reps)]
        elif isinstance(projection_matrices, list):
            if len(projection_matrices) != reps:
                raise ValueError(f"Number of projection matrices ({len(projection_matrices)}) must match the number of layers (reps={reps}).")
            for idx, mat in enumerate(projection_matrices):
                if not isinstance(mat, np.ndarray) or mat.shape != (3, 8):
                    raise ValueError(f"Each projection matrix must be a numpy array of shape (3,8). Error at index {idx}.")
            self.projection_matrices = projection_matrices
        else:
            raise ValueError("projection_matrices must be either None, a numpy array of shape (3,8), or a list of such arrays.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Cyclic Projected Rotational Mapping with Alternating Hybrid Entanglement.

        The 80-dimensional input vector is first normalized (if specified) and then partitioned into 10 groups of 8 features.
        For each layer l, a cyclic permutation is applied so that qubit j processes the feature group with index (j + l) mod 10.
        A fixed projection matrix B^(l) (of shape 3×8) is used to compute three rotation angles by taking the dot product
        with the selected feature group. These angles, scaled by π, are applied as RZ, RX, and RY rotations in sequence.

        After the rotations, an entanglement block is applied that alternates as follows:
          - Even layers (l even): Local, nearest-neighbor entanglement using CZ gates arranged in a ring.
          - Odd layers (l odd): Global, all-to-all entanglement using ControlledPhaseShift gates with φ = π/2.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must have {expected_features} features, but got {x.shape[0]}")

        # Normalize input features if required (assuming original range [0, 1], scale to [-1, 1])
        if self.normalize:
            x_norm = 2 * x - 1
        else:
            x_norm = x

        # Loop over each encoding layer
        for l in range(self.reps):
            # Get the projection matrix B^(l) of shape (3, 8) for this layer
            B = self.projection_matrices[l]
            
            # For each qubit, apply cyclic permutation and rotations
            for j in range(self.n_qubits):
                # Determine the feature group index via cyclic permutation: (j + l) mod n_qubits
                group_index = (j + l) % self.n_qubits
                start_idx = group_index * 8
                end_idx = start_idx + 8
                group_features = x_norm[start_idx:end_idx]

                # Compute rotation angles for the three rotations: dot product of each row of B with the feature group
                angles = np.pi * np.dot(B, group_features)  # angles is a 1D array of length 3
                
                # Apply rotations on qubit j: RZ, RX, RY
                qml.RZ(phi=angles[0], wires=j)
                qml.RX(phi=angles[1], wires=j)
                qml.RY(phi=angles[2], wires=j)
            
            # Apply entanglement block for the current layer
            if l % 2 == 0:
                # Even layer: Local (nearest-neighbor) entanglement in a ring using CZ gates
                for i in range(self.n_qubits):
                    qml.CZ(wires=[i, (i + 1) % self.n_qubits])
            else:
                # Odd layer: Global all-to-all entanglement using ControlledPhaseShift with fixed φ = π/2
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.ControlledPhaseShift(phi=np.pi/2, wires=[i, j])
