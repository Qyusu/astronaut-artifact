import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Enhanced Dual-Axis Block Map with Two-Step Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by dividing it into 8 non-overlapping
    blocks of 10 features each. For each feature within a block, the encoding is performed by:
      - Applying an RY rotation with an angle equal to 2π times the feature value.
      - Following with an RZ rotation with a phase offset given by:
            φ_j = (π/4) + (j-1)*(π/8)   for qubit j (indexed from 1 to 10).
        (In the implementation, since qubits are 0-indexed, the phase for qubit i is computed as
         base_phase + i * phase_increment, where base_phase defaults to π/4 and phase_increment to π/8.)

    After encoding each block, an intra-block entanglement is implemented via a fixed CNOT ladder
    acting sequentially on the qubits. Then, to enhance inter-block connectivity, a two-step global entanglement
    stage is applied:
      1. A Controlled-Z (CZ) ring network across all qubits.
      2. A fixed CNOT star configuration centered on the first qubit (wire 0).

    The overall circuit implements the transformation:

      Φ(x) = E_{CNOT}^{star} \; E_{CZ}^{global} \prod_{k=1}^{8} \Big[ E_{CNOT}^{(k)} \cdot \bigotimes_{j=1}^{10} 
             \Big( R_z\Big(\frac{\pi}{4} + (j-1)\frac{\pi}{8}\Big) \; R_y\Big(2\pi\, x_{10(k-1)+j}\Big) \Big) \Big] |0⟩^{\otimes10}

    Note:
        - The input vector x must be an 80-dimensional NumPy array with values normalized to the range [0, 1].
        - Although the design is independent of the number of qubits, this implementation is configured for a
          10-qubit simulator.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, base_phase: float = np.pi / 4, phase_increment: float = np.pi / 8) -> None:
        """
        Initialize the Enhanced Dual-Axis Block Map feature map.

        Args:
            n_qubits (int): Number of qubits (for this implementation, 10 qubits are expected).
            scaling (float, optional): Scaling factor for the RY rotation. Defaults to 2π.
            base_phase (float, optional): Base phase for the RZ rotation. Defaults to π/4.
            phase_increment (float, optional): Increment for the RZ phase offset per qubit. Defaults to π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.base_phase: float = base_phase
        self.phase_increment: float = phase_increment

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the enhanced feature map.

        The procedure is as follows:
          1. The 80-dimensional input is divided into non-overlapping blocks (num_blocks = 80/n_qubits).
          2. For each block, for each qubit:
             - Apply an RY rotation with angle = scaling * x_value.
             - Apply an RZ rotation with angle = base_phase + (qubit_index)*phase_increment.
          3. Apply an intra-block entanglement layer via a CNOT ladder on the qubits of the block.
          4. After processing all blocks, append a two-step global entanglement:
             a. A CZ ring network across all qubits.
             b. A CNOT star configuration with the first qubit (wire 0) as the center.

        Args:
            x (np.ndarray): Input data of shape (80,), with values normalized in [0, 1].
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by n_qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits

        # Process each block sequentially
        for block in range(num_blocks):
            # Dual-axis encoding for each qubit in the block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # Apply RY rotation with angle = 2π * x_value
                angle_ry: float = self.scaling * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])

                # Apply RZ rotation with a phase offset that varies per qubit
                angle_rz: float = self.base_phase + qubit * self.phase_increment
                qml.RZ(phi=angle_rz, wires=[qubit])

            # Intra-block entanglement using a CNOT ladder across the block's qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage:
        # Step 1: Apply a CZ ring network across all qubits
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # Step 2: Apply a CNOT star configuration centered on the first qubit (wire 0)
        for qubit in range(1, self.n_qubits):
            qml.CNOT(wires=[0, qubit])
