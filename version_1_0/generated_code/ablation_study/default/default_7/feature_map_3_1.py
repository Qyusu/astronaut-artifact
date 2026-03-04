import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SelectiveInterBlockEntanglementWithBlockRotationFeatureMap(BaseFeatureMap):
    """
    Selective Inter-Block Entanglement with Block Rotation feature map.

    This feature map divides an 80-dimensional PCA-reduced input into eight sequential blocks
    of features, each containing 10 features. For each block, the 10 features are scaled by 2π
    after applying fixed min–max normalization and are encoded via RY rotations on the 10 qubits.
    An intra-block entanglement layer, implemented as a CNOT ladder, follows each block's rotations
    to entangle adjacent qubits and capture local correlations.

    Furthermore, to incorporate essential global correlations without excessive interference,
    a selective inter-block entanglement layer is applied only between blocks 4 and 5. This layer
    uses a predetermined entanglement pattern (here, a cyclic pattern of CZ gates connecting pairs
    of qubits) to link qubits across the block boundary.

    The overall circuit is given by:

        Φ(x) = E_inter^(4,5) [ ∏_(l=1)^8 { E_intra^(l) ⋅ ( ⨂_(j=1)^10 RY(2π ⋅ norm(x_(10(l-1)+j)) ) ) } ] |0⟩^(⊗10)

    where norm(x) = (x - normalization_min) / (normalization_max - normalization_min) ensures
    each feature is scaled to [0, 1].

    Note:
      - The input x must be an 80-dimensional numpy array.
      - The number of qubits (n_qubits) multiplied by the number of blocks (num_blocks) must equal 80.
    """

    def __init__(self, n_qubits: int = 10, num_blocks: int = 8,
                 normalization_min: float = 0.0, normalization_max: float = 1.0) -> None:
        """
        Initialize the Selective Inter-Block Entanglement with Block Rotation feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            num_blocks (int, optional): Number of blocks (layers) into which the input is divided. Default is 8.
            normalization_min (float, optional): The minimum value for min–max normalization. Default is 0.0.
            normalization_max (float, optional): The maximum value for min–max normalization. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_blocks: int = num_blocks
        self.normalization_min: float = normalization_min
        self.normalization_max: float = normalization_max

        if self.normalization_max == self.normalization_min:
            raise ValueError("normalization_max and normalization_min must be different.")

        # Ensure that n_qubits * num_blocks equals 80
        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Selective Inter-Block Entanglement with Block Rotation feature map.

        For each block (layer):
          1. Each of the 10 features in the block is normalized using min–max scaling and then scaled by 2π,
             forming the rotation angle for an RY gate on each corresponding qubit.
          2. An intra-block entanglement layer is applied using a CNOT ladder across adjacent qubits.
          3. After the 4th block, a selective inter-block entanglement layer is applied using CZ gates in a
             cyclic pattern to connect qubits across the block boundary (i.e. between blocks 4 and 5).

        Args:
            x (np.ndarray): An 80-dimensional input vector. Each element is assumed to be in an arbitrary range
                            and is normalized using the provided min–max values.
        """
        # Process each block sequentially
        for block in range(self.num_blocks):
            # Apply the block rotations
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # Normalize the feature using fixed min–max scaling
                normalized_value: float = (x[feature_index] - self.normalization_min) / (self.normalization_max - self.normalization_min)
                # Compute the rotation angle scaled to [0, 2π]
                theta: float = 2 * np.pi * normalized_value
                qml.RY(phi=theta, wires=[qubit])
            
            # Apply intra-block entanglement via a CNOT ladder connecting adjacent qubits
            for wire in range(self.n_qubits - 1):
                qml.CNOT(wires=[wire, wire + 1])
            
            # Selectively apply inter-block entanglement after block 4 (i.e., between block 4 and block 5)
            if block == 3:
                # Example pattern: for even number of qubits, connect qubit j with qubit j + n_qubits//2
                half: int = self.n_qubits // 2
                for j in range(half):
                    qml.CZ(wires=[j, j + half])
