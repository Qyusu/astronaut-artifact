import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Multi-Basis Re-uploading Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by splitting it into 8 blocks, each acting
    on a 10-qubit subsystem. For each block l, the following steps are applied sequentially on the qubit register:

      S1         : Encode the data using a tensor product of RZ and RY rotations, with angles computed as 
                   λπ times the feature value, i.e., RZ(λπ * x) and RY(λπ * x).
      U_local    : Apply a circular chain of CNOT gates to establish local entanglement across adjacent qubits.
      H^(⊗10)    : Apply Hadamard gates on all 10 qubits to perform a global basis change.
      S2         : Re-upload the same block of data using RX and RZ rotations, again with angles λπ * x.
      U_star     : Implement a star entanglement layer where a designated hub qubit (qubit 0) is entangled via
                   CPHASE gates with all other qubits.
      U_global   : Apply a global all-to-all entanglement layer using CPHASE gates between every pair of qubits.

    The overall unitary map for one block is given by:

      Φ(x) = U_global · U_star · S2 · (H^(⊗10)) · U_local · S1

    where the rotations are scaled by a fixed parameter λ (lambda_scaling), and the phase shift for all CPHASE
    operations is set by cphase_angle.
    
    Note: The input x is expected to have 80 elements and each block maps to a 10-qubit system (80/10 = 8 blocks).
    """

    def __init__(self, n_qubits: int, lambda_scaling: float = 1.0, cphase_angle: float = np.pi/2) -> None:
        """Initialize the Hybrid Multi-Basis Re-uploading Map feature map.

        Args:
            n_qubits (int): Number of qubits per block (should be 10 for an 80-dimensional input split into 8 blocks).
            lambda_scaling (float): Fixed scaling parameter λ; the rotation angles are computed as λπ * x.
            cphase_angle (float): Fixed phase angle for the CPHASE gates in the entanglement layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.cphase_angle: float = cphase_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the circuit for the Hybrid Multi-Basis Re-uploading Map.
        
        The input vector x (of shape (80,)) is divided into blocks of size n_qubits. For each block, operations are
        applied in the following order:
          1. S1: Data encoding via RZ and RY rotations (angle = λπ * x).
          2. U_local: Local entanglement via a circular chain of CNOT gates.
          3. H^(⊗n_qubits): Global basis change by applying Hadamard gates on all qubits.
          4. S2: Re-uploading the data using RX and RZ rotations (angle = λπ * x).
          5. U_star: Star-pattern entanglement where qubit 0 is entangled with all other qubits via CPHASE.
          6. U_global: Global entanglement with an all-to-all network of CPHASE gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,) with each element in the range [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits
        
        for block in range(n_blocks):
            # Extract block features
            block_features: np.ndarray = x[block * self.n_qubits : (block + 1) * self.n_qubits]
            
            # Stage S1: Data encoding using RZ and RY rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * self.lambda_scaling * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])
            
            # U_local: Local entanglement using a circular chain of CNOT gates
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # Global basis change: Apply Hadamard gates on all qubits
            for j in range(self.n_qubits):
                qml.Hadamard(wires=[j])
            
            # Stage S2: Re-uploading the data using RX and RZ rotations
            for j in range(self.n_qubits):
                angle: float = np.pi * self.lambda_scaling * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # U_star: Star entanglement layer with qubit 0 as the hub
            for j in range(1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[0, j])
            
            # U_global: Global entanglement via an all-to-all network of CPHASE gates
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[j, k])
