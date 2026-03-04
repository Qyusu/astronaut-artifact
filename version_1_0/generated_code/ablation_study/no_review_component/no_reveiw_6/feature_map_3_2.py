import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# This implementation of the Triple-Permutation Cascaded Fourier Map processes an 80-dimensional
# normalized input by dividing it into 8 blocks for a 10-qubit layer (sequential encoding on a 10-qubit
# simulator). For each block, the circuit applies three stages of data re-uploading (S1, S2, S3), each
# followed (or preceded) by a fixed permutation (Permutation A, B, C) and an entanglement layer: a circular
# controlled-phase (U_CP1), a nearest-neighbor CNOT chain (U_linear) and a final star-pattern controlled-phase
# (U_star). An optional non-trainable scaling factor (s) may be applied to the rotation angles.


class SeedFeatureMap(BaseFeatureMap):
    """Triple-Permutation Cascaded Fourier Map quantum feature map.

    This feature map divides the 80-dimensional input vector into 8 blocks corresponding to operations on a 10-qubit
    layer. Within each block, the following operations are applied sequentially:
      S1: Data encoding layer where each qubit is rotated by R_Z(π · s · x) and R_X(π · s · x).
      P_A: First fixed permutation reordering the qubits via SWAP gates.
      U_CP1: A circular controlled-phase entanglement layer using ControlledPhaseShift gates.
      S2: A second data re-uploading layer using the same rotation gates.
      P_B: Second fixed permutation reordering the qubits.
      U_linear: A nearest-neighbor linear entanglement layer using CNOT gates.
      S3: A third data encoding layer using R_Z and R_X rotations.
      P_C: Third fixed permutation reordering the qubits.
      U_star: A star-pattern entanglement layer using ControlledPhaseShift from a hub qubit to all others.

    Optionally, a scaling factor (s) is applied to the rotation angles in each rotation layer. This feature map is designed
    to induce rich multiscale correlations in quantum feature space.
    """

    def __init__(self, n_qubits: int, scaling: float = 1.0, 
                 permutation_A: list = None, permutation_B: list = None, permutation_C: list = None) -> None:
        """Initialize the Triple-Permutation Cascaded Fourier Map.

        Args:
            n_qubits (int): Number of qubits per block (should be 10 for an 80-dimensional input divided into 8 blocks).
            scaling (float): Non-trainable scaling factor applied to rotation angles (default is 1.0).
            permutation_A (list): Fixed permutation for the first stage. If None and n_qubits==10, defaults to a cyclic shift left [1,2,...,9,0].
            permutation_B (list): Fixed permutation for the second stage. If None and n_qubits==10, defaults to a reverse order [9,8,...,0].
            permutation_C (list): Fixed permutation for the third stage. If None and n_qubits==10, defaults to swapping adjacent pairs [1,0,3,2,5,4,7,6,9,8].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling

        # Set default permutations if not provided
        if permutation_A is None:
            # Default: cyclic left shift: [1, 2, ..., n_qubits-1, 0]
            self.permutation_A = list(range(1, n_qubits)) + [0]
        else:
            self.permutation_A = permutation_A

        if permutation_B is None:
            # Default: reverse order: [n_qubits-1, n_qubits-2, ..., 0]
            self.permutation_B = list(reversed(range(n_qubits)))
        else:
            self.permutation_B = permutation_B

        if permutation_C is None:
            # Default: swap adjacent pairs for n_qubits=10: [1, 0, 3, 2, 5, 4, 7, 6, 9, 8]
            if n_qubits == 10:
                self.permutation_C = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8]
            else:
                self.permutation_C = list(range(n_qubits))
        else:
            self.permutation_C = permutation_C

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Triple-Permutation Cascaded Fourier Map.

        The 80-dimensional normalized input vector is divided into blocks of size 'n_qubits'. For each block:
          S1:  Apply R_Z(π·s·x) and R_X(π·s·x) to each qubit.
          P_A: Apply the first fixed permutation via SWAP gates.
          U_CP1: Apply circular controlled-phase entanglement using ControlledPhaseShift gates.
          S2:  Re-upload the data using identical rotations.
          P_B: Apply the second fixed permutation.
          U_linear: Apply a nearest-neighbor CNOT chain for linear entanglement.
          S3:  Apply a third rotation layer.
          P_C: Apply the third fixed permutation.
          U_star: Apply a star-pattern entanglement using ControlledPhaseShift from the hub qubit to all others.

        Args:
            x (np.ndarray): Input data of shape (80,), with elements normalized to [0, 1].
        """
        # Check that input dimension is a multiple of n_qubits
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        # Sequential encoding on a 10-qubit simulator: reuse wires 0,...,n_qubits-1 for each block
        for block in range(n_blocks):
            # Extract block features
            block_features: np.ndarray = x[block * self.n_qubits : (block + 1) * self.n_qubits]

            # --- Stage 1: Rotation Layer S1 ---
            for idx in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[idx])
                qml.RZ(phi=angle, wires=[idx])
                qml.RX(phi=angle, wires=[idx])

            # --- Permutation A ---
            self.apply_permutation(perm=self.permutation_A, block_offset=0)

            # --- Circular Controlled-Phase Entanglement U_CP1 ---
            for idx in range(self.n_qubits):
                target: int = (idx + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=np.pi, wires=[idx, target])

            # --- Stage 2: Rotation Layer S2 ---
            for idx in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[idx])
                qml.RZ(phi=angle, wires=[idx])
                qml.RX(phi=angle, wires=[idx])

            # --- Permutation B ---
            self.apply_permutation(perm=self.permutation_B, block_offset=0)

            # --- Linear Entanglement U_linear using CNOT chain ---
            for idx in range(self.n_qubits):
                target: int = (idx + 1) % self.n_qubits
                qml.CNOT(wires=[idx, target])

            # --- Stage 3: Rotation Layer S3 ---
            for idx in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[idx])
                qml.RZ(phi=angle, wires=[idx])
                qml.RX(phi=angle, wires=[idx])

            # --- Permutation C ---
            self.apply_permutation(perm=self.permutation_C, block_offset=0)

            # --- Star-Pattern Entanglement U_star using ControlledPhaseShift ---
            hub: int = 0
            for idx in range(1, self.n_qubits):
                qml.ControlledPhaseShift(phi=np.pi, wires=[hub, idx])

    def apply_permutation(self, perm: list, block_offset: int) -> None:
        """Apply a fixed permutation to the qubits via SWAP gates using cycle decomposition.

        Args:
            perm (list): A permutation list of length n_qubits specifying the new positions.
            block_offset (int): An offset added to the qubit indices (useful for parallel encoding).
        """
        n: int = self.n_qubits
        visited = [False] * n
        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = perm[j]
                # For a cycle of length k, perform (k - 1) SWAP operations
                if len(cycle) > 1:
                    for k in range(1, len(cycle)):
                        qml.SWAP(wires=[block_offset + cycle[0], block_offset + cycle[k]])
