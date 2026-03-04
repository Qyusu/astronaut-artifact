import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Dynamic Sequential Permutation Map with Dual Hadamard Layers feature map.
    
    This feature map encodes an 80-dimensional, PCA-reduced input by dividing it into blocks, each processed on a register
    of n_qubits (ideally 10 for an 80-feature input divided into 8 blocks). For each block, the circuit performs two sequential
    data encoding stages interleaved with entanglement and basis transformations. The operations per block are as follows:
      
      S1  : Encode the data using RZ and RY rotations on each qubit with rotation angles π*x, where x is the normalized feature.
      E1  : Apply a circular chain of nearest-neighbor CNOT gates (clockwise) to capture short-range correlations.
      H   : Apply a Hadamard layer on all qubits for a basis change.
      P1  : Implement a fixed cyclic permutation (cyclic shift by a fixed number of positions) via adjacent SWAP gates.
      S2  : Re-upload the data using RX and RZ rotations with rotation angles π*x in an alternate basis.
      E2  : Apply a reversed-order CNOT chain (counterclockwise) to further entangle locally.
      H   : Apply a second Hadamard layer on all qubits.
      U_global : Apply a global entanglement layer via an all-to-all network of ControlledPhaseShift gates.
    
    The overall unitary for one block is given by:
        Φ(x) = U_global · H · E2 · S2 · P1 · H · E1 · S1
    
    Each rotation uses an angle equal to π times the corresponding normalized feature value. The cyclic permutation (P1) is
    implemented as a cyclic left shift by a given number of positions, realized by repeated adjacent SWAP operations.
    """

    def __init__(self, n_qubits: int, shift: int = 3, cphase_angle: float = np.pi/4) -> None:
        """Initialize the Dynamic Sequential Permutation Map feature map.
        
        Args:
            n_qubits (int): Number of qubits per block (ideally 10 for an 80-dimensional input divided into 8 blocks).
            shift (int): Number of positions to cyclically shift during the permutation stage (default is 3).
            cphase_angle (float): The fixed phase angle used in the ControlledPhaseShift gates for global entanglement.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.shift: int = shift
        self.cphase_angle: float = cphase_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic Sequential Permutation Map with Dual Hadamard Layers.
        
        The input x (of shape (80,)) is divided into blocks of size n_qubits. For each block, the following operations are applied sequentially:
            1. S1  : Data encoding using RZ and RY rotations with angles π*x.
            2. E1  : Local entanglement via a circular chain of nearest-neighbor CNOT gates (clockwise).
            3. H   : Hadamard layer applied on all qubits.
            4. P1  : Fixed cyclic permutation (cyclic shift by 'shift' positions) implemented via adjacent SWAP gates.
            5. S2  : Re-uploading the data using RX and RZ rotations with angles π*x.
            6. E2  : Local entanglement via a reversed-order CNOT chain (counterclockwise).
            7. H   : Second Hadamard layer applied on all qubits.
            8. U_global : Global entanglement via an all-to-all network of ControlledPhaseShift gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values normalized in [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        for block in range(n_blocks):
            # Extract block features for the current block
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]
            
            # Stage S1: Apply RZ and RY rotations for linear data encoding
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])
            
            # Entanglement layer E1: Apply a circular chain of nearest-neighbor CNOT gates (clockwise)
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # First Hadamard layer: Apply Hadamard gate on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # Permutation P1: Implement a cyclic shift by 'shift' positions using successive adjacent SWAP gates
            for _ in range(self.shift):
                for j in range(self.n_qubits - 1):
                    qml.SWAP(wires=[j, j + 1])
            
            # Stage S2: Re-upload the data using RX and RZ rotations in an alternate basis
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # Entanglement layer E2: Apply a reversed-order CNOT chain (counterclockwise direction)
            for j in range(self.n_qubits):
                control: int = self.n_qubits - 1 - j
                target: int = (control + 1) % self.n_qubits
                qml.CNOT(wires=[control, target])
            
            # Second Hadamard layer: Apply Hadamard gate on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # Global entanglement U_global: Apply an all-to-all network of ControlledPhaseShift gates
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[j, k])
