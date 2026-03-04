import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Dual Re-uploading with Interleaved Basis Shift and Consolidated Entanglement Map.
    
    This feature map processes an 80-dimensional PCA-reduced input by dividing it into 8 blocks of 10 features.
    Each block is mapped onto a 10-qubit register using the following sequence of operations:

      S1         : For each qubit j, apply R_Y and R_Z rotations with an angle = λπx, where x is the input feature value and λ is a fixed scaling parameter.
      P_EO       : Rearrange the qubits using a fixed even-odd permutation (implemented via SWAP gates) to diversify local interactions.
      S2         : Re-upload the data with R_X and R_Z rotations using the same scaled angles.
      BasisShift : Apply a Hadamard layer (H^(⊗10)) to perform a basis shift, mixing the state before entanglement.
      U_circ     : Implement circular entanglement by applying ControlledPhaseShift (CPHASE) gates between each qubit and its neighbor in a circular topology.
      U_star     : Establish star entanglement by connecting qubit 5 (the hub) to all other qubits via CPHASE gates.
      U_global   : Apply a global all-to-all entanglement by executing CPHASE gates between every pair of qubits.
      H_final    : Conclude with a final Hadamard layer (H^(⊗10)) to fully mix the quantum state.

    All gate parameters are fixed and non-trainable, ensuring a deterministic and robust feature mapping that leverages both re-uploading and extensive entanglement.

    Hyperparameters:
      scaling     : Scaling factor λ for the input features (default is 1.0).
      circ_angle  : Phase angle for the circular entanglement layer (default is π/8).
      star_angle  : Phase angle for the star entanglement layer (default is π/8).
      global_angle: Phase angle for the global entanglement layer (default is π/4).

    Args:
        n_qubits (int): Number of qubits. This implementation is designed for a 10-qubit system.
    """
    def __init__(self, n_qubits: int, scaling: float = 1.0, circ_angle: float = np.pi/8, star_angle: float = np.pi/8, global_angle: float = np.pi/4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        if n_qubits != 10:
            raise ValueError("This feature map implementation is designed for a 10-qubit system.")
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.circ_angle: float = circ_angle
        self.star_angle: float = star_angle
        self.global_angle: float = global_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Dual Re-uploading with Interleaved Basis Shift and Consolidated Entanglement Map.
        
        The 80-dimensional input vector x is split into 8 blocks (each of 10 features).
        For each block, the circuit applies the following operations sequentially:
            S1         : R_Y and R_Z rotations with scaled angles λπx on each qubit.
            P_EO       : Even-odd permutation via SWAP gates.
            S2         : R_X and R_Z rotations with scaled angles λπx, re-uploading the data.
            BasisShift : A full Hadamard layer on all qubits to shift the basis.
            U_circ     : Circular entanglement via CPHASE gates between each qubit and its neighbor.
            U_star     : Star entanglement with qubit 5 as the hub, entangling it to all other qubits.
            U_global   : Global all-to-all entanglement via CPHASE gates across every qubit pair.
            H_final    : A final Hadamard layer on all qubits.
        
        Args:
            x (np.ndarray): Input data array of shape (80,), with each element normalized to [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits (10).")
        
        n_blocks: int = x.shape[0] // self.n_qubits
        
        for block in range(n_blocks):
            # Extract block of 10 features
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]
            
            # S1: Apply R_Y and R_Z rotations using scaled angles (scaling * π * feature)
            for j in range(self.n_qubits):
                angle: float = self.scaling * np.pi * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # P_EO: Fixed even-odd permutation using SWAP gates
            for j in range(0, self.n_qubits, 2):
                if j + 1 < self.n_qubits:
                    qml.SWAP(wires=[j, j + 1])
            
            # S2: Re-upload data using R_X and R_Z rotations with scaled angles
            for j in range(self.n_qubits):
                angle: float = self.scaling * np.pi * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # Interleaved Basis Shift: Full Hadamard layer applied on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # U_circ: Circular entanglement connecting each qubit to its neighbor
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.circ_angle, wires=[j, target])
            
            # U_star: Star entanglement with qubit 5 as the hub
            hub: int = 5
            for j in range(self.n_qubits):
                if j != hub:
                    qml.ControlledPhaseShift(phi=self.star_angle, wires=[hub, j])
            
            # U_global: Global all-to-all entanglement among all qubit pairs
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.global_angle, wires=[j, k])
            
            # H_final: Final Hadamard layer applied on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
