import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Integrated Even-Odd Permutation and Re-uploading Map with Consolidated Entanglement feature map.

    This feature map divides an 80-dimensional PCA-reduced MNIST input into 8 blocks,
    each mapped onto a 10-qubit register. For each block, the following operations are applied sequentially:
      
      S1      = ⊗[ R_Y(π*x)  ·  R_Z(π*x) ]                (initial encoding stage)
      P_EO    = Fixed even-odd permutation of qubits         (reordering qubits)
      S2      = ⊗[ R_X(π*x)  ·  R_Z(π*x) ]                (data re-uploading stage)
      U_circ  = ∏[ ControlledPhaseShift ] over neighbors     (circular entanglement)
      U_star  = ∏[ ControlledPhaseShift ] with a fixed center (star entanglement)
      U_global= ∏[ ControlledPhaseShift ] for all pairs       (global all-to-all entanglement)
      H       = ⊗ Hadamard                                   (final mixing)

    The overall unitary for each block l is:
      Φ(x) = H^(⊗10) · U_global^(l) · (U_star^(l) · U_circ^(l)) · S2^(l) · P_EO^(l) · S1^(l)

    Hyperparameters:
      - circ_angle  : Angle for circular entanglement (default π/8).
      - star_angle  : Angle for star entanglement (default π/8).
      - global_angle: Angle for global entanglement (default π/4).
      - The star entanglement is centered on qubit 5 (1-indexed) which corresponds to qubit index 4 (0-indexed).
    """

    def __init__(self, n_qubits: int, circ_angle: float = np.pi/8, star_angle: float = np.pi/8, global_angle: float = np.pi/4) -> None:
        """Initialize the Integrated Even-Odd Permutation and Re-uploading Map with Consolidated Entanglement.

        Args:
            n_qubits (int): Number of qubits per block (should divide the input dimension, e.g., 10 for an 80-dim input).
            circ_angle (float): Rotation angle for circular entanglement (default π/8).
            star_angle (float): Rotation angle for star entanglement (default π/8).
            global_angle (float): Rotation angle for global entanglement (default π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.circ_angle: float = circ_angle
        self.star_angle: float = star_angle
        self.global_angle: float = global_angle
        
        # Define the star center; using 4 corresponds to qubit 5 in 1-indexed notation
        self.star_center: int = 4

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Integrated Even-Odd Permutation and Re-uploading Map with Consolidated Entanglement.
        
        The input x is an 80-dimensional vector. It is divided into blocks of size n_qubits (e.g., 10).
        For each block, the circuit applies the following sequential operations:
            1. S1: Apply R_Y and R_Z rotations with angles π*x on each qubit.
            2. P_EO: Apply a fixed even-odd permutation using a series of SWAP gates to reorder qubits.
            3. S2: Re-upload the data by applying R_X and R_Z rotations with angles π*x on each qubit.
            4. U_circ: Implement circular entanglement via ControlledPhaseShift between neighboring qubits.
            5. U_star: Implement star entanglement centered on a fixed qubit (qubit index {star_center + 1} in 1-indexed notation).
            6. U_global: Implement global all-to-all entanglement via ControlledPhaseShift between all qubit pairs.
            7. H: Apply Hadamard gate on all qubits to mix the state.
        
        Args:
            x (np.ndarray): Input data of shape (80,) with values in [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits
        
        for block in range(n_blocks):
            # Extract block features
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]
            
            # S1: Initial encoding stage - apply R_Y and R_Z rotations on each qubit
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # P_EO: Fixed even-odd permutation using SWAP gates
            # Desired permutation: [0,1,2,...,9] -> [0,2,4,6,8,1,3,5,7,9]
            qml.SWAP(wires=[1, 2])
            qml.SWAP(wires=[3, 4])
            qml.SWAP(wires=[5, 6])
            qml.SWAP(wires=[7, 8])
            qml.SWAP(wires=[2, 3])
            qml.SWAP(wires=[3, 5])
            qml.SWAP(wires=[4, 7])
            qml.SWAP(wires=[6, 7])
            
            # S2: Re-uploading stage - apply R_X and R_Z rotations on each qubit
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # U_circ: Circular entanglement via ControlledPhaseShift between neighboring qubits
            for j in range(self.n_qubits):
                next_qubit: int = (j + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.circ_angle, wires=[j, next_qubit])
            
            # U_star: Star entanglement centered on a fixed qubit (star_center)
            for j in range(self.n_qubits):
                if j != self.star_center:
                    qml.ControlledPhaseShift(phi=self.star_angle, wires=[self.star_center, j])
            
            # U_global: Global all-to-all entanglement via ControlledPhaseShift between all qubit pairs
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.global_angle, wires=[j, k])
            
            # H: Apply Hadamard gate on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
