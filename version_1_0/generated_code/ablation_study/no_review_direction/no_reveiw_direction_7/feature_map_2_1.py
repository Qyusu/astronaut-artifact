import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added if needed


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Block Rotation with Global Cross-Block Entanglement feature map.

    This feature map encodes an 80-dimensional input vector by dividing it into
    adaptive blocks. In our implementation, since the quantum hardware is limited
    (e.g. a 10-qubit simulator), we partition the 80 features into as many blocks
    as qubits. Each block (by default 80/10 = 8 features) is encoded onto one qubit
    by sequentially applying RY rotations (with rotation angles computed as 2π scaled
    by a normalization factor). In a hardware setting with more qubits one would
    additionally implement a local entanglement (CNOT ladder) among qubits of the same
    block. Here, we simulate the idea by encoding the block sequentially on one qubit.
    A global entanglement layer is then applied across the blocks using a ring
    connectivity pattern (other topologies such as star can be implemented via the
    optional parameter).

    The overall circuit (without measurement) is given by:
      For each block b:
         for each feature in block b:
             RY(2π * (weight) * feature) on wire b
         [local intra-block entanglement omitted since one wire per block]
      Global entanglement layer connecting block representative qubits.

    Args:
        n_qubits (int): Number of qubits in the circuit (and hence number of blocks).
        total_features (int): Dimensionality of the input feature vector (default 80).
        global_topology (str): Connectivity for global entanglement. Options: 'ring' or 'star'.
                               Default is 'ring'.
    """

    def __init__(self, n_qubits: int, total_features: int = 80, global_topology: str = "ring") -> None:
        """Initialize the Adaptive Block Rotation with Global Cross-Block Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (and blocks) to be used in the circuit.
            total_features (int): Total number of features. Default is 80.
            global_topology (str): Global entanglement topology. Default is 'ring'.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features
        self.global_topology: str = global_topology

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80-dimensional input vector x is partitioned into blocks. Each block is
        encoded on one qubit via a sequence of RY rotations. Finally, a global
        entanglement layer is applied among the representative qubits.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        # Ensure the input dimension is as expected
        if len(x) != self.total_features:
            raise ValueError(f"Expected input dimension {self.total_features}, got {len(x)}.")

        # Determine block size. Using ceiling so that all features are covered.
        block_size: int = int(np.ceil(self.total_features / self.n_qubits))

        # Process each block and encode on the corresponding qubit
        for b in range(self.n_qubits):
            start: int = b * block_size
            end: int = min((b + 1) * block_size, self.total_features)
            block_features: np.ndarray = x[start:end]
            
            # In a full adaptive design the weights would be derived from explained variances.
            # Here we assume uniform weights within the block.
            if len(block_features) == 0:
                continue
            weight: float = 1.0 / len(block_features)
            
            # Sequentially apply RY rotations for each feature in the block.
            # Note: successive RY rotations on the same qubit add up.
            for feature in block_features:
                angle: float = 2 * np.pi * weight * feature
                qml.RY(phi=angle, wires=b)
            
            # Local intra-block entanglement (e.g., a CNOT ladder) would be applied if
            # multiple qubits were allocated per block. With one qubit per block, this step is omitted.

        # Global entanglement layer connecting representative qubits from each block.
        if self.global_topology == "ring":
            # Implement a ring topology: chain CNOTs from qubit 0 -> 1 -> ... -> n-1, then connect last to first.
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
        elif self.global_topology == "star":
            # Implement a star topology: use the first qubit as the hub
            for i in range(1, self.n_qubits):
                qml.CNOT(wires=[0, i])
        else:
            # If no valid global topology is specified, no global entanglement is applied.
            pass