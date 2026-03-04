import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualPatternDeterministicCyclicReuploadingMapWithOptimizedRotationOrder(BaseFeatureMap):
    """Dual-Pattern Deterministic Cyclic Re-uploading Map with Optimized Rotation Order.

    This feature map deterministically encodes an 80-dimensional, pre-normalized input to a 10-qubit quantum circuit
    via cyclic re-uploading. Three mapping functions are used to assign segments of the input to three rotations per qubit:
      f(l, j, 1) = ((j + l) mod 80) + 1
      f(l, j, 2) = ((j + l + 20) mod 80) + 1
      f(l, j, 3) = ((j + l + 40) mod 80) + 1
    where l is the layer index (starting from 1) and j is the qubit index (starting from 0).

    The rotation order alternates between layers:
      - Even layers (l even): RX – RY – RZ
      - Odd layers  (l odd):  RZ – RY – RX
    The rotations use fixed scaling factors gamma, alpha, and beta (for RX, RY, and RZ respectively) and an optional extra
    scaling factor delta. After the rotations in each layer, a two-stage entanglement is applied:
      1. A staircase block that entangles adjacent qubits.
      2. A hybrid complete graph block that entangles qubits with more distant neighbors to promote global connectivity.

    Args:
        n_qubits (int): Number of qubits (will be 10 for execution).
        layers (int): Number of re-uploading layers. Default is 8.
        alpha (float): Scaling factor for the RY rotation. Default is 1.0.
        beta (float): Scaling factor for the RZ rotation. Default is 1.0.
        gamma (float): Scaling factor for the RX rotation. Default is 1.0.
        delta (float): Optional extra scaling factor for all rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, delta: float = 1.0) -> None:
        """Initialize the Dual-Pattern Deterministic Cyclic Re-uploading Map.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of re-uploading layers. Defaults to 8.
            alpha (float, optional): Scaling factor for the RY rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RZ rotation. Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            delta (float, optional): Extra fixed scaling factor. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.delta: float = delta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Pattern Deterministic Cyclic Re-uploading Map.

        For each layer l (indexed 0 to layers-1, corresponding to l+1 in the formulas) and each qubit j, three sequential
        rotations are applied. The rotation angles use fixed mapping functions:
            f(l, j, 1) = ((j + (l+1)) mod 80)       [applied as RX in even layers, RZ in odd layers]
            f(l, j, 2) = ((j + (l+1) + 20) mod 80)  [applied as RY in both cases]
            f(l, j, 3) = ((j + (l+1) + 40) mod 80)  [applied as RZ in even layers, RX in odd layers]
        The rotation order alternates:
            - Even layers (l+1 even): RX (γ), then RY (α), then RZ (β).
            - Odd layers  (l+1 odd):  RZ (β), then RY (α), then RX (γ).
        Each rotation angle is scaled by the respective factor and an extra fixed scaling factor delta.
        After the rotations in each layer, a two-stage entanglement operation is applied:
            1. A staircase block entangling adjacent qubits.
            2. A hybrid complete graph block that entangles non-adjacent qubits for global connectivity.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Expected to be pre-normalized and scaled (e.g., to [0, 2π]).
        """
        
        def feature_index(layer: int, qubit: int, offset: int) -> int:
            """Compute the feature index from the input vector for a given layer, qubit, and offset.

            The mapping function (in 0-indexed form) is:
                index = ((qubit + (layer + 1) + offset) mod 80)
            where offset is 0, 20, or 40 for the first, second, and third rotation, respectively.

            Args:
                layer (int): Layer index (0-indexed, corresponding to l+1 in the formula).
                qubit (int): Qubit index.
                offset (int): Offset to be added (0, 20, or 40).

            Returns:
                int: The corresponding feature index in the range [0, 79].
            """
            return ((qubit + (layer + 1) + offset) % 80)
        
        # Loop over each re-uploading layer
        for layer in range(self.layers):
            # Apply rotations for each qubit based on the mapping functions and rotation order
            for qubit in range(self.n_qubits):
                # Compute indices for the three rotations using the fixed offsets
                idx1: int = feature_index(layer, qubit, 0)
                idx2: int = feature_index(layer, qubit, 20)
                idx3: int = feature_index(layer, qubit, 40)
                
                # Determine rotation order based on whether the layer (l+1) is even or odd
                if ((layer + 1) % 2) == 0:
                    # Even layer: Order: RX, then RY, then RZ
                    qml.RX(phi=self.gamma * self.delta * x[idx1], wires=[qubit])
                    qml.RY(phi=self.alpha * self.delta * x[idx2], wires=[qubit])
                    qml.RZ(phi=self.beta  * self.delta * x[idx3], wires=[qubit])
                else:
                    # Odd layer: Order: RZ, then RY, then RX
                    qml.RZ(phi=self.beta  * self.delta * x[idx1], wires=[qubit])
                    qml.RY(phi=self.alpha * self.delta * x[idx2], wires=[qubit])
                    qml.RX(phi=self.gamma * self.delta * x[idx3], wires=[qubit])
            
            # Entanglement Stage 1: Staircase block connecting adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            
            # Entanglement Stage 2: Hybrid complete graph block for global connectivity
            # Here, each qubit is entangled with qubits at offsets 2 and 4 (mod n_qubits)
            for qubit in range(self.n_qubits):
                target1: int = (qubit + 2) % self.n_qubits
                target2: int = (qubit + 4) % self.n_qubits
                qml.CNOT(wires=[qubit, target1])
                qml.CNOT(wires=[qubit, target2])
