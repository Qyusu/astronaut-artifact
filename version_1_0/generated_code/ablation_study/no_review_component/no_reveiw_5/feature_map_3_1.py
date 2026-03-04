import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PreEntangledHybridMultiBasisFeatureMap(BaseFeatureMap):
    """
    Pre-Entangled Hybrid Multi-Basis Feature Map

    This feature map first applies a pre-entanglement layer using an all-to-all controlled-phase (CP) gate pattern
    to establish global qubit correlations. The 80 normalized input features are divided into four sequential
    blocks, each consisting of 20 features. In each block:
      1. The first 10 features are encoded onto the qubits using RY rotations with angles π * feature_value.
      2. A global entanglement layer is applied using controlled-Z (CZ) gates between every pair of qubits.
      3. The next 10 features are encoded via RZ rotations with angles 2π * feature_value.
      4. A ring-structured CP entanglement layer (with cyclic boundary conditions) is applied to reinforce local correlations.
    Finally, a post-entanglement layer using an all-to-all CP gate pattern is applied.

    The design leverages both global and local entanglement to maximize quantum feature interactions while remaining
    a non-trainable, linear mapping from classical data to quantum states.
    """

    def __init__(self, n_qubits: int, cp_pre: float = np.pi/4, cp_post: float = np.pi/4, cp_ring: float = np.pi/4) -> None:
        """
        Initialize the Pre-Entangled Hybrid Multi-Basis Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of the number of qubits, it is
                            intended to be executed on a 10-qubit simulator.
            cp_pre (float, optional): The phase angle for the pre-entanglement all-to-all CP layer. Default is π/4.
            cp_post (float, optional): The phase angle for the post-entanglement all-to-all CP layer. Default is π/4.
            cp_ring (float, optional): The phase angle for the ring-structured CP entanglement layer. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_pre: float = cp_pre
        self.cp_post: float = cp_post
        self.cp_ring: float = cp_ring

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Pre-Entangled Hybrid Multi-Basis Feature Map.

        The circuit applies the following sequence:
          1. Pre-entanglement: All-to-all CP layer using cp_pre.
          2. For each of the 4 blocks (each block uses 20 features):
             a. Encode 10 features with RY rotations (angle = π * feature) per qubit.
             b. Global entanglement using CZ gates among every pair of qubits.
             c. Encode the next 10 features with RZ rotations (angle = 2π * feature) per qubit.
             d. Local ring-structured entanglement using CP gates linking each qubit to its neighbor (cyclic).
          3. Post-entanglement: All-to-all CP layer using cp_post.

        Args:
            x (np.ndarray): 80-dimensional input array of normalized features.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must be 80-dimensional, but got {x.shape[0]} elements.")

        # Pre-entanglement: all-to-all CP layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_pre, wires=[i, j])

        n_blocks = 4
        features_per_block = 20  
        
        # Process each of the 4 blocks sequentially
        for r in range(n_blocks):
            base_idx = r * features_per_block

            # Step 1: Encode first 10 features using RY rotations (global basis)
            for qubit in range(self.n_qubits):
                angle = np.pi * x[base_idx + qubit]
                qml.RY(phi=angle, wires=qubit)

            # Step 2: Global entanglement with controlled-Z (CZ) gates
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

            # Step 3: Encode next 10 features using RZ rotations (local basis)
            for qubit in range(self.n_qubits):
                angle = 2 * np.pi * x[base_idx + self.n_qubits + qubit]
                qml.RZ(phi=angle, wires=qubit)

            # Step 4: Local ring-structured CP entanglement (cyclic)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cp_ring, wires=[qubit, next_qubit])

        # Post-entanglement: all-to-all CP layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_post, wires=[i, j])
