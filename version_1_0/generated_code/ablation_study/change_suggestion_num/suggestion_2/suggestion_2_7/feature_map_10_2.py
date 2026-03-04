import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedUniformRawFeatureBlockMap(BaseFeatureMap):
    """
    Simplified Uniform Raw Feature Block Map with Standard Global Entanglement
    
    This feature map partitions an 80-dimensional normalized PCA-reduced input into eight
    distinct blocks of 10 features each. In each block, every feature is encoded on a
    corresponding qubit by applying two rotations:
      
      - A RY rotation with an angle = 2π · (feature value), ensuring a linear transformation.
      - A RZ rotation with a fixed phase offset φ(j) = π/4 + (j-1)·(π/8) for the j-th qubit (j=1,...,10).
      
    Local intra-block entanglement is produced by a fixed CNOT ladder connecting adjacent qubits.
    Global correlations are established via a two-tier entanglement strategy:
      1. A cyclic CZ ring network, which applies CZ gates in a cyclic manner across all qubits.
      2. A CNOT star configuration that aggregates block-level information onto a designated hub qubit.
    
    Although the map is defined for an 80-dimensional feature space, it is implemented on a 10-qubit
    simulator by reusing the qubit register for each block.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, 
                 offset: float = np.pi / 4, phase_stride: float = np.pi / 8, 
                 hub: int = 0) -> None:
        """
        Initialize the Simplified Uniform Raw Feature Block Map feature map.
        
        Args:
            n_qubits (int): Number of qubits in the register (should correspond to the block size, e.g., 10).
            scaling (float, optional): Scaling factor for the RY rotations (default: 2π).
            offset (float, optional): Base phase offset for the RZ rotations (default: π/4).
            phase_stride (float, optional): Increment of phase per qubit for the RZ rotations (default: π/8).
            hub (int, optional): Designated hub qubit for the CNOT star configuration (default: 0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.offset: float = offset
        self.phase_stride: float = phase_stride
        self.hub: int = hub

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Simplified Uniform Raw Feature Block Map.
        
        The procedure is as follows:
          1. Partition the 80-dimensional input vector into blocks of length equal to n_qubits (here, 10).
          2. For each block:
             a. Encode each feature on its corresponding qubit using dual rotations:
                - RY rotation with angle = 2π * (feature value)
                - RZ rotation with angle = π/4 + (qubit index)*(π/8)
             b. Apply an intra-block CNOT ladder to entangle adjacent qubits locally.
          3. Apply global entanglement:
             a. A cyclic CZ ring network across the qubits.
             b. A CNOT star configuration with a designated hub qubit.
        
        Args:
            x (np.ndarray): Input data of shape (80,). Must be divisible by n_qubits.
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} must be divisible by the number of qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits
        
        # Process each block sequentially using the available qubit register
        for block in range(num_blocks):
            start_idx: int = block * self.n_qubits
            end_idx: int = start_idx + self.n_qubits
            block_features: np.ndarray = x[start_idx:end_idx]
            
            # Apply rotations for each qubit in the block
            for qubit in range(self.n_qubits):
                # RY rotation: angle = 2π * (feature value)
                angle_ry: float = self.scaling * block_features[qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
                
                # RZ rotation: angle = π/4 + (qubit index)*(π/8) [qubit index adjusted for 0-indexing]
                angle_rz: float = self.offset + qubit * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Intra-block entanglement: Apply a CNOT ladder connecting adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
                
        # Global entanglement stage
        
        # 1. Apply a cyclic CZ ring network across the qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 2. Apply a CNOT star configuration using the designated hub qubit
        for qubit in range(self.n_qubits):
            if qubit != self.hub:
                qml.CNOT(wires=[self.hub, qubit])
