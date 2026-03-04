import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Dual Re-uploading Even-Odd Map with Adaptive Scaling and Enhanced Consolidated Entanglement feature map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 blocks, each processed on a 10-qubit
    register. For each block, the following operations are applied sequentially:

      S1:  Each qubit is encoded by applying R_Y and R_Z rotations with angles computed as α · x, where α is
           an adaptive scaling factor (default π/4).
      P_EO: A fixed even-odd permutation is applied via SWAP gates to shuffle qubit states.
      S2:  The same classical data is re-uploaded via R_X and R_Z rotations with angles α · x.
      U_circ: A circular entanglement layer is implemented by applying ControlledPhaseShift gates between each
              qubit and its neighbor (with the last qubit connected to the first).
      U_star: A star entanglement layer centered on qubit 5 entangles it with every other qubit.
      H    : An intermediate Hadamard layer is applied on all qubits for basis transformation.
      U_global: A global all-to-all entanglement layer is implemented via ControlledPhaseShift gates on every
                pair of qubits.
      H_final: A final Hadamard layer is applied to ensure full mixing of the quantum state.

    The overall feature map for each block is given by:
      Φ(x) = H_final · U_global · (⊗ H) · (U_star · U_circ) · S2 · P_EO · S1
      where the rotations are computed using the adaptive scaling factor α and the ControlledPhaseShift
      operations use fixed phase angles.

    Args:
        n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
        alpha (float): Adaptive scaling factor for data encoding (default π/4).
        circ_angle (float): Phase angle for the circular entanglement layer (default π/8).
        star_angle (float): Phase angle for the star entanglement layer (default π/8).
        global_angle (float): Phase angle for the global entanglement layer (default π/4).

    Note: The input features are assumed to be normalized to [0, 1], so angles are computed as α · x.
    """

    def __init__(self, n_qubits: int, alpha: float = np.pi/4, circ_angle: float = np.pi/8,
                 star_angle: float = np.pi/8, global_angle: float = np.pi/4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("This feature map implementation is designed for a 10-qubit system.")
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.circ_angle: float = circ_angle
        self.star_angle: float = star_angle
        self.global_angle: float = global_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual Re-uploading Even-Odd Map with Adaptive Scaling and
        Enhanced Consolidated Entanglement.
        
        The 80-dimensional input x is divided into 8 blocks (each block of size 10) and for each block the following
        operations are applied:
          1. S1: Encode data using R_Y and R_Z rotations with angles = α · x.
          2. P_EO: Apply a fixed even-odd permutation using SWAP gates.
          3. S2: Re-upload the data using R_X and R_Z rotations with angles = α · x.
          4. U_circ: Apply a circular entanglement layer by connecting each qubit with its neighbor via ControlledPhaseShift.
          5. U_star: Entangle a central qubit (qubit 5) with all other qubits using ControlledPhaseShift.
          6. H: Apply an intermediate Hadamard layer on all qubits.
          7. U_global: Apply global all-to-all entanglement via ControlledPhaseShift gates.
          8. H_final: Apply a final Hadamard layer for complete state mixing.
        
        Args:
            x (np.ndarray): Input data of shape (80,), with each feature in [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits (10).")

        n_blocks: int = x.shape[0] // self.n_qubits

        for block in range(n_blocks):
            # Extract features for the current block
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]

            # S1: Initial encoding with R_Y and R_Z rotations (angle = alpha * feature)
            for j in range(self.n_qubits):
                angle: float = self.alpha * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])

            # P_EO: Fixed even-odd permutation via SWAP gates
            # For a 10-qubit system, a simple fixed permutation is implemented as follows:
            qml.SWAP(wires=[1, 2])
            qml.SWAP(wires=[3, 4])
            qml.SWAP(wires=[5, 6])
            qml.SWAP(wires=[7, 8])

            # S2: Second encoding (data re-uploading) with R_X and R_Z rotations
            for j in range(self.n_qubits):
                angle: float = self.alpha * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])

            # U_circ: Circular entanglement layer - connect each qubit to its neighbor
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.circ_angle, wires=[j, target])

            # U_star: Star entanglement layer centered on qubit 5
            center: int = 5
            for j in range(self.n_qubits):
                if j != center:
                    qml.ControlledPhaseShift(phi=self.star_angle, wires=[center, j])

            # Intermediate Hadamard layer on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])

            # U_global: Global all-to-all entanglement using ControlledPhaseShift gates
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.global_angle, wires=[j, k])

            # H_final: Final Hadamard layer for full state mixing
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
