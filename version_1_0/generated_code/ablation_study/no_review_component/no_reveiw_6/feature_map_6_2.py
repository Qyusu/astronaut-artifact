import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Streamlined Dual-Stage Permutation and Basis Change Map feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced input by splitting it into 8 blocks, each of which
    is processed on a 10-qubit subsystem. For each block l, the following operations are performed in sequence:

      S1         : Each qubit is encoded with fixed rotations RZ and RX using angles π*x, where x is the
                   corresponding normalized feature value.
      P_A        : A fixed permutation is applied to the qubits via SWAP gates to reorder the qubit indices
                   (here implemented as swapping qubit pairs (0,5), (1,6), (2,7), (3,8), (4,9)).
      H^(⊗10)    : A layer of Hadamard gates is applied to all qubits to perform a global basis change.
      S2         : The same block of data is re-uploaded through RY and RZ rotations (angle = π*x) to reinforce
                   the encoding.
      P_B        : A second fixed permutation reorders the qubits (implemented as swapping qubit pairs (0,9),
                   (1,8), (2,7), (3,6), (4,5)).
      U_global   : A global entanglement layer is applied via an all-to-all network of ControlledPhaseShift gates
                   between every pair of qubits.

    The overall unitary for one block is given by:
      Φ(x) = U_global · P_B · S2 · (H^(⊗10)) · P_A · S1
    
    Note: The input x is expected to have 80 features, and is divided into blocks of size 10 (80/10 = 8 blocks).
    """

    def __init__(self, n_qubits: int, cphase_angle: float = np.pi/4) -> None:
        """Initialize the Streamlined Dual-Stage Permutation and Basis Change feature map.
        
        Args:
            n_qubits (int): Number of qubits per block (should be 10 for an 80-dimensional input divided into 8 blocks).
            cphase_angle (float): Fixed phase angle for the controlled phase shift gates in the global entanglement layer.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cphase_angle: float = cphase_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Dual-Stage Permutation and Basis Change Map.
        
        The input vector x (of shape (80,)) is divided into blocks of size n_qubits. For each block, the circuit
        implements the following sequence:
          1. S1: Data encoding via RZ and RX rotations with angles π*x.
          2. P_A: Fixed permutation using SWAP gates to reorder qubits.
          3. H^(⊗n_qubits): Global basis change by applying Hadamard gates on all qubits.
          4. S2: Re-uploading the data using RY and RZ rotations with angles π*x.
          5. P_B: Second fixed permutation using SWAP gates.
          6. U_global: Global entanglement via an all-to-all network of ControlledPhaseShift gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values normalized in [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits
        
        for block in range(n_blocks):
            # Extract the block of features
            block_features: np.ndarray = x[block * self.n_qubits : (block + 1) * self.n_qubits]
            
            # Stage S1: Apply RZ and RX rotations on each qubit for fixed linear encoding
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Permutation P_A: Fixed permutation implemented via SWAP gates
            # Swapping pairs: (0,5), (1,6), (2,7), (3,8), (4,9) reorders the qubits
            for (i, k) in [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]:
                qml.SWAP(wires=[i, k])
            
            # Global basis change: Apply Hadamard gates on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # Stage S2: Re-upload the data using RY and RZ rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * float(block_features[j])
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # Permutation P_B: Second fixed permutation via SWAP gates
            # Swapping pairs: (0,9), (1,8), (2,7), (3,6), (4,5) reorder the qubits
            for (i, k) in [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]:
                qml.SWAP(wires=[i, k])
            
            # U_global: Global entanglement layer applying an all-to-all network of ControlledPhaseShift gates
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[j, k])
