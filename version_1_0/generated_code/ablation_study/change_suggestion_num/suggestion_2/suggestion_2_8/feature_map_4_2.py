import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DoubleLayerBlockRingFeatureMap(BaseFeatureMap):
    """
    Double Layer Block Ring Feature Map

    This feature map partitions the 80-dimensional input into contiguous blocks, with each block assigned to a specific qubit
    based on the input's natural ordering. For a system with Q qubits (e.g., 10 qubits), the input is divided into Q blocks
    (each of size 80/Q, e.g., 8 features per qubit). Each qubit then encodes its block of features by applying a fixed
    sequence of rotations: RZ, RX, and RY. The rotation angle for each gate is given by:
        angle = scaling_factor * π * feature_value
    where feature_value is drawn from the normalized input (values in [0, 1]).

    In each layer, after encoding the block via the rotation gates, a ring entanglement is applied using CNOT gates
    that connect adjacent qubits in a circular (ring) topology. The process is repeated in two layers to capture higher-order
    correlations and inter-feature interactions.

    Overall, the complete operator is given by:
        U(x) = U_ring^(2) (⊗_{q=1}^{Q} U_q^(2)(x)) U_ring^(1) (⊗_{q=1}^{Q} U_q^(1)(x))
    with the quantum kernel computed as:
        K(x,x') = |⟨0| U†(x) U(x') |0⟩|²

    Note:
      - The input x is assumed to be an 80-dimensional vector with values normalized in [0, 1].
      - Each qubit q (0-indexed) is assigned the block:
            x[block_size * q : block_size * (q + 1)]
      - The rotation gates are applied in the order: RZ (if (j+1) mod 3 == 1), RX (if (j+1) mod 3 == 2),
        and RY (if (j+1) mod 3 == 0) for the j-th feature in the block (using 1-indexing for decision).
    """
    
    def __init__(self, n_qubits: int, scaling_factor: float = 1.0) -> None:
        """Initialize the Double Layer Block Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit.
            scaling_factor (float, optional): Constant scaling factor k for the rotation angles (default is 1.0).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_factor: float = scaling_factor

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Double Layer Block Ring Feature Map.

        The 80-dimensional input x (with values in [0, 1]) is divided into contiguous blocks, one per qubit.
        For qubit q, the block of features is defined as:
            block = x[q * block_size : (q + 1) * block_size],
        where block_size = len(x) // n_qubits.

        Within each block, a fixed sequence of rotation gates is applied in the order:
            - RZ if (j+1) mod 3 == 1
            - RX if (j+1) mod 3 == 2
            - RY if (j+1) mod 3 == 0
        with the rotation angle computed as
            angle = scaling_factor * π * feature_value.

        After the encoding layer, a ring entanglement layer is applied by executing CNOT gates connecting each qubit to
        its successive neighbor (with the last qubit connected back to the first). This encoding and entanglement cycle is
        then repeated in a second layer.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        num_features: int = x.shape[0]  # Expected to be 80
        
        # Ensure that the number of features is divisible by the number of qubits
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {num_features} is not divisible by n_qubits {self.n_qubits}.")
        block_size: int = num_features // self.n_qubits
        
        # --------------------- Layer 1: Encoding ---------------------
        for qubit in range(self.n_qubits):
            start: int = qubit * block_size
            end: int = (qubit + 1) * block_size
            block = x[start:end]
            
            # Apply the sequence of rotations for the block assigned to this qubit
            for j, feature in enumerate(block):
                angle: float = self.scaling_factor * np.pi * feature
                # Use 1-indexing for the position in the block
                if (j + 1) % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif (j + 1) % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                elif (j + 1) % 3 == 0:
                    qml.RY(phi=angle, wires=[qubit])
        
        # --------------------- Layer 1: Ring Entanglement ---------------------
        # Apply CNOT gates in a ring configuration
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
        
        # --------------------- Layer 2: Encoding ---------------------
        for qubit in range(self.n_qubits):
            start = qubit * block_size
            end = (qubit + 1) * block_size
            block = x[start:end]
            
            # Apply the same sequence of rotations for the second encoding layer
            for j, feature in enumerate(block):
                angle = self.scaling_factor * np.pi * feature
                if (j + 1) % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif (j + 1) % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                elif (j + 1) % 3 == 0:
                    qml.RY(phi=angle, wires=[qubit])
        
        # --------------------- Layer 2: Ring Entanglement ---------------------
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
