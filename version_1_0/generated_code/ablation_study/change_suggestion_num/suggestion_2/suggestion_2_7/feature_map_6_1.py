import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Block-Dependent Phase Map with Triple Global Entanglement

    This feature map encodes an 80-dimensional PCA-reduced input by dividing it into 8 non-overlapping
    blocks of 10 features each. Within each block, for every feature on qubit j (0-indexed) in block k (0-indexed),
    the following operations are applied:
      - An RY rotation with an angle = 2π * x_value, providing a linear data encoding.
      - An RZ rotation with a phase offset given by:
            φ(j, k) = π/4 + ((j) + (k)) * (π/10),
        which introduces a block-dependent phase tailored to both the qubit and block indices.

    After the local encoding in each block, intra-block correlations are enhanced via a fixed CNOT ladder connecting
    the 10 qubits. This is followed by a three-tier global entanglement strategy:
      1. A CZ ring network that interconnects the qubits in a circular (ring) topology.
      2. A CNOT star configuration that centralizes entanglement through a designated hub qubit (the last qubit).
      3. A bipartite entanglement layer that connects qubits from the first half of the register to the second half.

    The overall operation is given by:

      Φ(x) = E_{bipartite} · E_{CNOT}^{star} · E_{CZ}^{global} · ∏_{k=1}^{8} [E_{CNOT}^{(k)} · ⨂_{j=1}^{10} ( R_z(π/4 + ((j-1)+(k-1))π/10) R_y(2π x_{10(k-1)+j}) )] |0⟩^{⊗10}

    Note:
      - The input vector x must be an 80-dimensional NumPy array with values normalized to [0, 1].
      - This implementation is designed to be run on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, scaling: float = 2 * np.pi, base_phase: float = np.pi / 4, phase_stride: float = np.pi / 10) -> None:
        """
        Initialize the Block-Dependent Phase Map with Triple Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            scaling (float, optional): Scaling factor for the RY rotation (default = 2π).
            base_phase (float, optional): Base phase offset for RZ rotation (default = π/4).
            phase_stride (float, optional): Increment for the phase offset per qubit/block index (default = π/10).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.base_phase: float = base_phase
        self.phase_stride: float = phase_stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The circuit is constructed as follows:
          1. The 80-dimensional input is divided into 8 blocks (num_blocks), each containing 10 features.
          2. For each block (indexed by k) and for each qubit (indexed by j):
             - Apply an RY rotation with angle = scaling * x_value.
             - Apply an RZ rotation with angle = base_phase + (j + k) * phase_stride,
               where j and k are the 0-indexed qubit and block indices respectively.
          3. For each block, apply an intra-block entanglement using a fixed CNOT ladder connecting qubits 0 to n_qubits-1.
          4. After processing all blocks, apply a three-tier global entanglement strategy:
             a. A CZ ring network over all qubits (circular connectivity).
             b. A CNOT star configuration using the last qubit as the hub.
             c. A bipartite entanglement layer that connects qubits in the first half with those in the second half.

        Args:
            x (np.ndarray): Input data of shape (80,), with each value in [0, 1].
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by n_qubits {self.n_qubits}.")
        
        num_blocks: int = total_features // self.n_qubits
        
        # Process each block sequentially
        for block in range(num_blocks):
            # For each qubit in the register, encode the corresponding feature from the current block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # RY rotation: linear encoding of the feature value
                angle_ry: float = self.scaling * x[feature_index]
                qml.RY(phi=angle_ry, wires=[qubit])
                
                # RZ rotation: block- and qubit-dependent phase offset
                # Using 0-indexed values: φ = base_phase + (qubit + block) * phase_stride
                angle_rz: float = self.base_phase + (qubit + block) * self.phase_stride
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Intra-block entanglement: Apply a fixed CNOT ladder across the qubits in the block
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
        
        # Global entanglement stage:
        # 1. CZ ring network: Connect each qubit to its neighbor in a circular fashion
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # 2. CNOT star configuration: Use the last qubit as the hub, entangling it with all other qubits
        hub: int = self.n_qubits - 1
        for qubit in range(self.n_qubits):
            if qubit != hub:
                qml.CNOT(wires=[hub, qubit])
        
        # 3. Bipartite entanglement: Connect qubits from the first half of the register to the second half
        half: int = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])
