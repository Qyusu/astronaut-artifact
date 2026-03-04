import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedInterleavedGlobalFusionReuploadingFeatureMapV6(BaseFeatureMap):
    """
    Optimized Interleaved Global-Fusion Reuploading Feature Map - V6

    This feature map is designed for a 10-qubit system with an 80-dimensional input vector. The input is divided
    into 8 sequential blocks, each block providing 10 features. For each block the following operations are applied:

      1. U_reupload: Each qubit i (for i=0,...,9) is encoded with an RY rotation (angle = π * x) followed by an RZ
         rotation (angle = 2π * x), where the feature x is drawn from the corresponding block.

      2. U_star: A star entanglement layer is applied by connecting qubit 0 with every other qubit using CZ gates.
         (Note: In the literature, this is sometimes described as qubit 1 influencing others, but here we use 0-indexing.)

      3. U_ring: A cyclic ring entanglement layer is implemented by applying CZ gates between each qubit and its
         adjacent neighbor (with cyclic wrap-around).

    After processing all 8 blocks in an interleaved fashion, a final global entanglement layer (U_global) is applied
    by executing CZ gates between every unique pair of qubits. This global entanglement is arranged with parallelism in
    mind to reduce circuit depth.

    Overall, the feature map implements the transformation:
      |Φ(x)⟩ = U_global ∏_(j=1)^8 [ U_ring · U_star · U_reupload^(j)(x) ] |0⟩^(⊗10)

    where:
      U_reupload^(j)(x) = ⨂_(i=1)^(10)[ R_y(π·x_(10(j-1)+i)) R_z(2π·x_(10(j-1)+i)) ],
      U_star = ∏_(i=2)^(10) CZ(1,i),
      U_ring = ∏_(i=1)^(10) CZ(i, (i mod 10)+1),
      U_global = ∏_(1 ≤ i < j ≤ 10) CZ(i,j).

    Note: The input x must be an 80-dimensional NumPy array with values normalized in [0, 1].
    """
    def __init__(self, n_qubits: int, 
                 reupload_ry_factor: float = np.pi, 
                 reupload_rz_factor: float = 2 * np.pi) -> None:
        """
        Initialize the Optimized Interleaved Global-Fusion Reuploading Feature Map - V6.

        Args:
            n_qubits (int): Number of qubits. (For an 80-dimensional input divided into 8 blocks, n_qubits should be 10.)
            reupload_ry_factor (float, optional): Scaling factor for RY rotations in the reupload encoding. Defaults to π.
            reupload_rz_factor (float, optional): Scaling factor for RZ rotations in the reupload encoding. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # For an 80-dimensional input divided into blocks, each block has n_qubits features.
        self.num_blocks: int = 8
        
        # Scaling factors for the reupload encoding on each block
        self.reupload_ry_factor: float = reupload_ry_factor
        self.reupload_rz_factor: float = reupload_rz_factor

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Interleaved Global-Fusion Reuploading Feature Map - V6.

        The circuit steps are as follows for each of the 8 blocks:
          1. U_reupload: For each qubit, apply RY and then RZ rotations with angles scaled by π and 2π respectively.
          2. U_star: Apply a star entanglement by connecting qubit 0 with all other qubits using CZ gates.
          3. U_ring: Apply ring entanglement by executing CZ gates between each qubit and its cyclic neighbour.
        After processing all blocks, a global entanglement layer U_global is applied, connecting every unique pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_dim = self.num_blocks * self.n_qubits
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_dim}.")
        
        # Process each block sequentially
        for block in range(self.num_blocks):
            block_start = block * self.n_qubits
            # U_reupload: Encode each qubit with the feature from the current block
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                feature_value = x[feature_index]
                qml.RY(phi=self.reupload_ry_factor * feature_value, wires=[qubit])
                qml.RZ(phi=self.reupload_rz_factor * feature_value, wires=[qubit])
            
            # U_star: Star entanglement - connect qubit 0 with each other qubit
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
            
            # U_ring: Ring entanglement - cyclically connect adjacent qubits
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
        
        # U_global: Global entanglement - connect every unique pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
