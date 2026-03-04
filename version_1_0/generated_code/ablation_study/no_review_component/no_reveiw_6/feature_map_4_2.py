import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# This implementation defines the Dual-Permutation Enhanced Cascaded Fourier Map V2 feature map.
# The 80-dimensional input vector is divided into 8 blocks, each mapped onto a 10-qubit register.
# For each block, the following operations are applied sequentially:
#   S1:  Data encoding via RZ and RX rotations with angles π·x_i
#   P_A: A fixed permutation on the qubit indices to reshuffle the qubit order
#   U_CP: Circular controlled-phase entanglement using ControlledPhaseShift gates between nearest neighbors
#   S2:  A second encoding stage using RZ and RY rotations with angles π·x_i
#   U_star: A star-pattern entanglement layer where qubit 1 acts as a hub linking to all other qubits
# 
# The controlled-phase shift operations use a fixed phase angle (cphase_angle) provided as a hyper-parameter.
# Data normalization is required so that the rotations scaled by π operate in an optimal regime.


class SeedFeatureMap(BaseFeatureMap):
    """Dual-Permutation Enhanced Cascaded Fourier Map V2 quantum feature map.

    This feature map processes an 80-dimensional PCA-reduced input by dividing it into 8 blocks,
    each of which is encoded onto a 10-qubit register (n_qubits=10). For each block, the circuit applies:
      S1:  Each qubit is rotated via RZ and RX (angle = π * scaling * x_i).
      P_A: A fixed permutation operator that reorders the qubit indices according to a preset pattern.
      U_CP: A circular controlled-phase entanglement layer using ControlledPhaseShift gates between adjacent qubits
            (with periodic boundary conditions).
      S2:  A second encoding stage with RZ and RY rotations (angle = π * scaling * x_i) re-uploading the data.
      U_star: A star-pattern entanglement layer where qubit 1 acts as the hub entangling with all other qubits.

    Args:
        n_qubits (int): Number of qubits per block (recommended 10 for an 80-dimensional input divided into 8 blocks).
        scaling (float): Scaling factor for rotation angles (default is 1.0).
        permutation_PA (list): Fixed permutation for stage P_A. If None and n_qubits==10, defaults to [2, 5, 8, 1, 4, 7, 0, 3, 6, 9].
        cphase_angle (float): The fixed phase angle for controlled-phase entangling operations (default is π/2).
    """

    def __init__(self, n_qubits: int, scaling: float = 1.0, permutation_PA: list = None, cphase_angle: float = np.pi/2) -> None:
        """Initialize the Dual-Permutation Enhanced Cascaded Fourier Map V2 feature map.

        Args:
            n_qubits (int): Number of qubits per block (recommended 10 for 80-dimensional inputs).
            scaling (float): Scaling factor for rotation angles (default 1.0).
            permutation_PA (list): Fixed permutation on qubit indices; if None, a default non-trivial permutation is used for 10 qubits.
            cphase_angle (float): Fixed phase angle for ControlledPhaseShift entanglement layers (default is π/2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        
        if permutation_PA is None:
            if self.n_qubits == 10:
                # Default non-trivial permutation for a 10-qubit register
                self.permutation_PA = [2, 5, 8, 1, 4, 7, 0, 3, 6, 9]
            else:
                self.permutation_PA = list(range(n_qubits))  # Identity permutation for other qubit counts
        else:
            self.permutation_PA = permutation_PA
        
        self.cphase_angle: float = cphase_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Create the circuit for the Dual-Permutation Enhanced Cascaded Fourier Map V2 feature map.

        The input vector (of shape (80,)) is divided into blocks of size 'n_qubits'. For each block, the following
        stages are executed sequentially:
          S1:  Each qubit is rotated by RZ and RX with angles π * scaling * x_i, encoding the data linearly.
          P_A: A fixed permutation is applied to rearrange the qubit order to enhance symmetry and noise resilience.
          U_CP: A circular controlled-phase entanglement layer couples neighboring qubits via ControlledPhaseShift gates.
          S2:  A second encoding stage applies RZ and RY rotations with angles π * scaling * x_i, re-uploading data.
          U_star: A star-pattern entanglement layer applies ControlledPhaseShift gates from qubit 1 (hub) to all other qubits.

        Args:
            x (np.ndarray): Input data of shape (80,), normalized to [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        # Process each block sequentially using the same set of qubits
        for block in range(n_blocks):
            # Extract features for the current block
            block_features: np.ndarray = x[block * self.n_qubits : (block + 1) * self.n_qubits]

            # --- Stage S1: First Data Encoding with RZ and RX ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])

            # --- P_A: Fixed Permutation on Qubits ---
            self.apply_permutation(perm=self.permutation_PA, block_offset=0)

            # --- U_CP: Circular Controlled-Phase (CPHASE) Entanglement Layer ---
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[j, target])

            # --- Stage S2: Second Data Encoding with RZ and RY ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])

            # --- U_star: Star-Pattern Entanglement Layer ---
            # Here, qubit 1 (i.e., index 1) acts as the hub entangling with every other qubit
            hub: int = 1
            for j in range(self.n_qubits):
                if j != hub:
                    qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[hub, j])

    def apply_permutation(self, perm: list, block_offset: int) -> None:
        """Apply a fixed permutation to the qubits using SWAP gates via cycle decomposition.

        The permutation reorders the qubit indices to promote permutation invariance and mitigate noise.
        SWAP gates are applied along the cycles of the permutation.

        Args:
            perm (list): A list of length n_qubits specifying the target permutation of qubit indices.
            block_offset (int): Offset for global qubit numbering (useful when qubits are part of a larger register).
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
                # For cycles of length > 1, execute a series of SWAPs
                if len(cycle) > 1:
                    for idx in range(1, len(cycle)):
                        qml.SWAP(wires=[block_offset + cycle[0], block_offset + cycle[idx]])
