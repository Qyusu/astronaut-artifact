import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class HybridMultiBasisEntangledFeatureMap(BaseFeatureMap):
    """
    Hybrid Multi-Basis Entangled Feature Map

    This feature map encodes an 80-dimensional classical input into a quantum state on a fixed number of qubits (e.g., 10 qubits).
    The 80 PCA-reduced features are partitioned into four blocks (each of 20 features).
    In each block, the first 10 features are encoded via RY rotations with angles scaled by π, followed by an all-to-all CZ entanglement layer.
    Then, the next 10 features are encoded via RZ rotations with angles scaled by 2π, followed by a ring-structured ControlledPhaseShift (CP) layer.
    Optionally, a global entanglement layer (all-to-all CZ) is applied after all blocks to capture inter-block correlations.

    This implementation is non-trainable and uses strictly linear operations.
    """

    def __init__(self, n_qubits: int, cp_angle: float = np.pi/4, use_global_entanglement: bool = True) -> None:
        """
        Initialize the Hybrid Multi-Basis Entangled Feature Map.

        Args:
            n_qubits (int): Number of qubits to be used. For this feature map, it is expected to be 10.
            cp_angle (float, optional): Fixed phase angle for the ring-structured controlled phase gate. Default is π/4.
            use_global_entanglement (bool, optional): Whether to apply an additional global entanglement layer after processing all blocks. Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_angle: float = cp_angle
        self.use_global_entanglement: bool = use_global_entanglement

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Multi-Basis Entangled Feature Map.
        The input x is expected to be an 80-dimensional array (from PCA-reduced MNIST data).

        For each of the 4 blocks (each block contains 20 features):
          1. Apply RY rotations on each of the n_qubits with angle = π * x_feature (first 10 features).
          2. Apply an all-to-all CZ entanglement layer among these qubits.
          3. Apply RZ rotations on each qubit with angle = 2π * x_feature (next 10 features).
          4. Apply a ring-structured ControlledPhaseShift layer to entangle neighboring qubits.

        Optionally, a global all-to-all CZ entanglement layer is applied after processing all blocks.

        Args:
            x (np.ndarray): Input data sample, shape (80,).
        """
        # Optionally, verify that the input data has 80 features
        if x.shape[0] != 80:
            raise ValueError(f"Input data must be of dimension 80, but got {x.shape[0]}")
        
        n_blocks = 4        
        block_size = 20     

        # Process each block sequentially
        for block in range(n_blocks):
            base_idx = block * block_size
            
            # 1. Encode first 10 features via RY rotations (angle scaled by π)
            for qubit in range(self.n_qubits):
                angle = np.pi * x[base_idx + qubit]
                qml.RY(phi=angle, wires=qubit)

            # 2. All-to-all CZ entanglement within the block for global intra-block correlations
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # 3. Encode the next 10 features via RZ rotations (angle scaled by 2π)
            for qubit in range(self.n_qubits):
                angle = 2 * np.pi * x[base_idx + 10 + qubit]
                qml.RZ(phi=angle, wires=qubit)

            # 4. Ring-structured ControlledPhaseShift (CP) layer to capture local correlations
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cp_angle, wires=[qubit, next_qubit])

        # Optional global entanglement layer to link qubits across blocks
        if self.use_global_entanglement:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
