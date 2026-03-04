import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Layered Incremental Phase with Dual Re-uploading and Hybrid Entanglement Map.

    This feature map takes an 80-dimensional, PCA-reduced input vector and divides it into 8 blocks of 10 features.
    Each block is encoded onto a 10-qubit register through the following sequential operations:

      S1   : Tensor product encoding using R_Y and R_Z rotations with angles π * x (linear non-trainable mapping).
      P_EO : Fixed even-odd permutation implemented via SWAP gates to reorder qubits for improved connectivity.
      S2   : First re-uploading stage using R_X and R_Z rotations with angles π * x.
      P_inc: Incremental phase layer applying a PhaseShift of (j+1)·π/8 on qubit j (j=0,...,9), injecting systematic phase shifts.
      S3   : Second re-uploading stage using R_Y and R_X rotations with angles π * x.
      U_circ: Local circular entanglement connecting each qubit with its neighbor using ControlledPhaseShift gates.
      U_star: Star entanglement centered on qubit 5 that entangles it with all other qubits.
      U_global: Global all-to-all entanglement via ControlledPhaseShift gates on every pair of qubits.
      H_final: Final Hadamard layer applied on all qubits to fully mix the quantum state.

    The overall unitary for each block is given by:
      Φ(x) = H^(⊗10) · U_global · (U_star · U_circ) · S3 · P_inc · S2 · P_EO · S1

    All rotation angles are fixed and computed deterministically from the input features,
    ensuring linearity and robustness in the feature mapping.

    Args:
        n_qubits (int): Number of qubits (this implementation is intended for a 10-qubit system).
        circ_angle (float): Phase angle for the circular entanglement layer (default π/8).
        star_angle (float): Phase angle for the star entanglement layer (default π/8).
        global_angle (float): Phase angle for the global entanglement layer (default π/4).
    """

    def __init__(self, n_qubits: int, circ_angle: float = np.pi/8, star_angle: float = np.pi/8, global_angle: float = np.pi/4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("This feature map implementation is designed for a 10-qubit system.")
        self.n_qubits: int = n_qubits
        self.circ_angle: float = circ_angle
        self.star_angle: float = star_angle
        self.global_angle: float = global_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layered Incremental Phase with Dual Re-uploading and Hybrid Entanglement Map.
        
        The 80-dimensional input vector x is divided into 8 blocks (each block contains 10 features).
        For each block, the following operations are applied sequentially:

          S1    : For each qubit j, apply R_Y and R_Z rotations with angle = π * x feature.
          P_EO  : Apply a fixed even-odd permutation via SWAP gates (swapping adjacent qubits).
          S2    : For each qubit j, apply R_X and R_Z rotations with angle = π * x feature.
          P_inc : For each qubit j, apply a PhaseShift with angle = (j+1)·(π/8).
          S3    : For each qubit j, apply R_Y and R_X rotations with angle = π * x feature.
          U_circ: Apply circular entanglement by connecting each qubit to its neighbor using ControlledPhaseShift.
          U_star: Apply star entanglement centered on qubit 5, entangling it with every other qubit.
          U_global: Apply global all-to-all entanglement using ControlledPhaseShift gates across all qubit pairs.
          H_final: Apply a final Hadamard gate on all qubits.
        
        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits (10).")
        
        n_blocks: int = x.shape[0] // self.n_qubits
        
        for block in range(n_blocks):
            # Extract the block of 10 features for the current layer
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]
            
            # S1: Initial encoding with R_Y and R_Z rotations using angles π * feature
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # P_EO: Fixed even-odd permutation via SWAP gates (swap adjacent qubits)
            for j in range(0, self.n_qubits, 2):
                if j + 1 < self.n_qubits:
                    qml.SWAP(wires=[j, j + 1])
            
            # S2: First re-uploading stage using R_X and R_Z rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # P_inc: Incremental phase layer applying a fixed PhaseShift on each qubit
            for j in range(self.n_qubits):
                inc_angle: float = (j + 1) * (np.pi / 8)
                qml.PhaseShift(phi=inc_angle, wires=[j])
            
            # S3: Second re-uploading stage using R_Y and R_X rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # U_circ: Local circular entanglement connecting neighboring qubits
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.circ_angle, wires=[j, target])
            
            # U_star: Star entanglement centered on qubit 5
            center: int = 5
            for j in range(self.n_qubits):
                if j != center:
                    qml.ControlledPhaseShift(phi=self.star_angle, wires=[center, j])
            
            # U_global: Global all-to-all entanglement using ControlledPhaseShift gates
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.global_angle, wires=[j, k])
            
            # H_final: Final Hadamard layer applied on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
