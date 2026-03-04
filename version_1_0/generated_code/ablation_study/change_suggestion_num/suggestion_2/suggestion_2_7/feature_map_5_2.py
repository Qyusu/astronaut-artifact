import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Variable Phase Offset Block Map with Augmented Star Entanglement

    This feature map encodes an 80-dimensional PCA-reduced input by dividing it into 8 non-overlapping
    blocks of 10 features each. Within each block, a dual-axis encoding is performed where:
      - Each feature value is encoded using an RY rotation with angle = 2π * x_value.
      - An RZ rotation is applied with a phase offset computed as φ_j = π/4 + j*(π/10).
        Note: Here j is taken to be 1-indexed (thus implemented as (qubit_index+1)).

    After encoding each block, an intra-block entanglement is achieved via a fixed CNOT ladder on the qubits
    of the block. Finally, a two-layer global entanglement scheme is appended:
      1. A CZ ring network that creates a circular entanglement among all qubits.
      2. A CNOT star configuration centered on qubit 10 (i.e., the last qubit in a 10-qubit system).

    The overall operation is given by:

      Φ(x) = E_{CNOT}^{star} • E_{CZ}^{global} ∏_{k=1}^{8} \Big[ E_{CNOT}^{(k)} • \bigotimes_{j=1}^{10} 
              \Big( R_z(π/4 + j*(π/10)) • R_y(2π·x_{10(k-1)+j}) \Big) \Big] |0⟩^{⊗10}

    Note:
      - The input vector x must be an 80-dimensional NumPy array with values in [0, 1].
      - Although the idea is independent of the number of qubits, this implementation is tailored for a
        10-qubit simulator.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, base_phase: float = np.pi / 4, phase_stride: float = np.pi / 10) -> None:
        """
        Initialize the Variable Phase Offset Block Map with Augmented Star Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, 10 qubits are expected.
            scaling (float, optional): Scaling factor for the RY rotation, default is 2π.
            base_phase (float, optional): Base phase offset for the RZ rotation, default is π/4.
            phase_stride (float, optional): Increment added to the phase offset per qubit, default is π/10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.base_phase: float = base_phase
        self.phase_stride: float = phase_stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The procedure is as follows:
          1. Divide the 80-dimensional input into non-overlapping blocks (num_blocks = 80/n_qubits).
          2. For each block and for each qubit (representing a feature):
             - Apply an RY rotation with angle = scaling * x_value.
             - Apply an RZ rotation with angle = base_phase + (qubit_index + 1) * phase_stride.
          3. Apply an intra-block entanglement layer using a CNOT ladder across the block's qubits.
          4. Append a two-stage global entanglement:
             a. A CZ ring network connecting all qubits in a circular topology.
             b. A CNOT star configuration centered on the last qubit (qubit index n_qubits - 1).

        Args:
            x (np.ndarray): Input data of shape (80,), with values normalized to the range [0, 1].
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by n_qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits

        # Process each block sequentially
        for block in range(num_blocks):
            # Dual-axis encoding for all qubits in the block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # Apply RY rotation with angle = scaling * x_value
                angle_ry: float = self.scaling * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])

                # Apply RZ rotation with a variable phase offset: π/4 + (qubit_index+1) * π/10
                angle_rz: float = self.base_phase + (qubit + 1) * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])

            # Intra-block entanglement: fixed CNOT ladder across the block's qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage:
        # Step 1: CZ ring network across all qubits (circular entanglement)
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # Step 2: CNOT star configuration centered on qubit 10 (i.e., the last qubit, index n_qubits - 1)
        center_qubit: int = self.n_qubits - 1
        for qubit in range(self.n_qubits):
            if qubit != center_qubit:
                qml.CNOT(wires=[center_qubit, qubit])
