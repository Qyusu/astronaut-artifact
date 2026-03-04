import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Uniform Dual-Axis Block Map with Two-Tier Global Entanglement

    This feature map divides an 80-dimensional PCA-reduced input vector into 8 non-overlapping blocks,
    each consisting of 10 features. Within each block, every feature is sequentially encoded on a 10-qubit
    register using a dual-axis approach:
      - An RY gate is applied with a rotation angle of 2π * x, converting the normalized input
        to an amplitude-encoded rotation.
      - A parallel RZ gate is applied with a fixed, qubit-dependent phase offset given by
        φ(j) = π/4 + (j-1)*(π/8) (with j as the qubit index starting at 1), adding a phase dimension.

    After local encoding in each block, a fixed intra-block CNOT ladder entangles the 10 qubits to
    capture local correlations. For global inter-block entanglement, the circuit applies:
      1. A CZ ring network that cyclically connects all qubits.
      2. A CNOT star configuration where a fixed hub qubit (default qubit 0) entangles with all other qubits.

    The overall circuit is defined as:

        Φ(x) = E_{CNOT}^{star}  ·  E_{CZ}^{global}  ·  ∏_{k=1}^{8} [ E_{CNOT}^{(k)} ⨂_{j=1}^{10} ( R_z(π/4 + (j-1)(π/8)) · R_y(2π·x_{10(k-1)+j}) ) ] |0⟩^(⊗10)
    
    Note: Although the complete feature vector has 80 dimensions, the encoding is performed sequentially on
    a 10-qubit simulator by reusing the same qubits for each block.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, offset: float = np.pi / 4, phase_stride: float = np.pi / 8, hub: int = 0) -> None:
        """
        Initialize the Uniform Dual-Axis Block Map with Two-Tier Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits used for encoding (should be 10 for an 80-dimensional input divided into 8 blocks).
            scaling (float, optional): Scaling factor for RY rotations (default: 2π).
            offset (float, optional): Base phase offset for RZ rotations (default: π/4).
            phase_stride (float, optional): Increment for phase offset in RZ rotations (default: π/8).
            hub (int, optional): The fixed hub qubit for the CNOT star configuration (default: 0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.offset: float = offset
        self.phase_stride: float = phase_stride
        self.hub: int = hub

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum feature map circuit.

        The circuit operates as follows:
          1. The 80-dimensional input vector x is divided into num_blocks = 80/n_qubits blocks (i.e. 8 blocks).
          2. For each block k (0-indexed) and for each qubit j (0-indexed corresponding to j+1 in formula):
             a. Apply an RY rotation with angle = scaling * x[block * n_qubits + j].
             b. Apply an RZ rotation with angle = offset + j * phase_stride, which represents the fixed
                phase offset for qubit (j+1).
          3. Within each block, apply a CNOT ladder to entangle qubits locally.
          4. After processing all blocks, apply the two-tier global entanglement:
             a. A CZ ring network that cyclically connects all qubits.
             b. A CNOT star configuration using a fixed hub qubit that controls all other qubits.

        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized to [0, 1].
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} must be divisible by the number of qubits {self.n_qubits}.")

        num_blocks: int = total_features // self.n_qubits  # Expected to be 8 for an 80-dimensional input

        # Process each block sequentially
        for block in range(num_blocks):
            # Apply dual-axis encoding on each qubit in the block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # RY rotation encoding the amplitude information via x
                angle_ry: float = self.scaling * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])
                
                # RZ rotation adding a fixed phase offset based on qubit index
                angle_rz: float = self.offset + (qubit) * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])

            # Intra-block entanglement: Create a CNOT ladder to link the qubits within the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])

        # Global entanglement stage
        # 1. CZ ring network: Each qubit is connected cyclically to its neighbor
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 2. CNOT star configuration: Use the fixed hub qubit to connect with all other qubits
        for qubit in range(self.n_qubits):
            if qubit != self.hub:
                qml.CNOT(wires=[self.hub, qubit])
