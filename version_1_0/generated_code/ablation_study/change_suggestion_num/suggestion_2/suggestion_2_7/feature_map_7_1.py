import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Simplified Block Map with Fixed Dual-Axis Encoding

    This feature map partitions an 80-dimensional PCA-reduced input into 8 non-overlapping blocks, each
    containing 10 features. For each block, the following operations are applied on a 10-qubit register:
      - Each feature is encoded via a linear RY rotation with angle = 2π * x, mapping the normalized
        input value x into the rotation angle.
      - A parallel RZ rotation with a fixed, qubit-dependent phase offset is applied, where the phase is
        given by φ(j) = π/4 + (j-1)·(π/8) for qubit index j (with j=1,...,10). This phase is uniform across all
        blocks.
      - Within each block, a CNOT ladder entangles the qubits to capture local correlations.

    After processing all blocks, a two-tier global entanglement strategy is applied:
      1. A CZ ring network that cyclically connects all 10 qubits.
      2. A CNOT star configuration where a fixed hub qubit entangles with all other qubits to
         foster inter-block correlations.

    The overall circuit is given by:
        Φ(x) = E_{CNOT}^{star} · E_{CZ}^{global} · ∏_{k=1}^{8} [ E_{CNOT}^{(k)} ⨂_{j=1}^{10} ( R_z(π/4 + (j-1)·(π/8)) · R_y(2π · x_{10·(k-1)+j}) ) ] |0⟩^(⊗10)
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, offset: float = np.pi/4, phase_stride: float = np.pi/8, hub: int = 0) -> None:
        """
        Initialize the Simplified Block Map with Fixed Dual-Axis Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            scaling (float, optional): Scaling factor for the RY rotations (default = 2π).
            offset (float, optional): Base phase offset for the RZ rotations (default = π/4).
            phase_stride (float, optional): Phase increment for the RZ rotations (default = π/8).
            hub (int, optional): The fixed hub qubit for the CNOT star configuration (default = 0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.offset: float = offset
        self.phase_stride: float = phase_stride
        self.hub: int = hub

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the feature map.

        The circuit is built as follows:
          1. The 80-dimensional input x is divided into 8 blocks (num_blocks), each with 10 features.
          2. For each block k (0-indexed) and for each qubit j (0-indexed, corresponding to j+1 in the formula):
             a. Apply an RY rotation with angle = scaling * x[block * n_qubits + j].
             b. Apply an RZ rotation with angle = offset + (j) * phase_stride, which corresponds to the
                formula φ(j) = π/4 + (j-1)·(π/8) when j is 1-indexed.
          3. Within each block, apply a CNOT ladder across the qubits to create intra-block entanglement.
          4. Apply global entanglement:
             a. A CZ ring network that cyclically connects each qubit to its neighbor.
             b. A CNOT star configuration using a fixed hub qubit to entangle with all other qubits.

        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized in [0, 1].
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} must be divisible by the number of qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits  # Expected to be 8 for an 80-dimensional input

        # Process each block independently
        for block in range(num_blocks):
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit

                # Linear encoding: RY rotation with angle = 2π * x[feature_index]
                angle_ry: float = self.scaling * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])

                # Fixed phase encoding: RZ rotation with angle = π/4 + (j-1)*(π/8), where j = qubit + 1
                angle_rz: float = self.offset + (qubit) * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])

            # Intra-block entanglement: Apply a CNOT ladder across the 10 qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement
        # 1. CZ ring network: Connect each qubit with its neighbor in a cyclic topology
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 2. CNOT star configuration: Use a fixed hub qubit to entangle with all other qubits
        for qubit in range(self.n_qubits):
            if qubit != self.hub:
                qml.CNOT(wires=[self.hub, qubit])
