import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SeedFeatureMap(BaseFeatureMap):
    """
    Cyclic Permutation Multi-axis Feature Map with Diagonal and Nearest-Neighbor Entanglement.
    
    This feature map partitions an 80-dimensional input into 8 layers, with each layer encoding 10 features
    on a 10-qubit register. For each layer l (0 to 7) and for each qubit j (0 to 9), the corresponding feature
    x[10*l + j] is encoded through a sequence of three rotations: RX, RZ, and RY, with rotation angles set as
    alpha*x, beta*x, and gamma*x respectively. Following the rotations, a dual entanglement block is applied:
      1. Nearest-neighbor entanglement via controlled-Z (CZ) gates connecting adjacent qubits (with periodic
         boundary conditions).
      2. Diagonal entanglement via CZ gates pairing qubits in a staggered manner (e.g., qubit 0 with qubit 5,
         qubit 1 with qubit 6, etc.).
    Finally, between layers a fixed cyclic permutation is performed using a SWAP network, effectively rotating
    the qubit register to enhance cross-feature correlations.

    Note: Although the design is independent of the number of qubits, the current implementation is intended
    for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, alpha: float = np.pi, beta: float = np.pi/2, gamma: float = np.pi/3) -> None:
        """
        Initialize the Cyclic Permutation Multi-axis Feature Map with Diagonal and Nearest-Neighbor Entanglement.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the current implementation).
            num_layers (int): Number of layers to encode the 80 features (default: 8).
            alpha (float): Scaling factor for the RX rotation (default: pi).
            beta (float): Scaling factor for the RZ rotation (default: pi/2).
            gamma (float): Scaling factor for the RY rotation (default: pi/3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

        # Define a fixed cyclic permutation mapping for a simple rotation: 
        # mapping: 0->1, 1->2, ..., n_qubits-2 -> n_qubits-1, n_qubits-1 -> 0
        self.cyclic_permutation: List[int] = list(range(1, self.n_qubits)) + [0]

    def apply_cyclic_permutation(self) -> None:
        """
        Apply a fixed cyclic permutation on the qubit register using SWAP gates.
        This permutation rotates the quantum state so that the state from wire 0 moves to the last wire,
        and all other states shift by one position.
        """
        # Decompose the cyclic permutation into a series of SWAP operations.
        # For permutation [1,2,...,n_qubits-1,0], we can sequentially swap adjacent qubits.
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The circuit operates in 8 layers. In each layer l (0-indexed):
          - For each qubit j (0 to 9), the feature x[10*l + j] is encoded by applying
            RX(α*x), RZ(β*x), and RY(γ*x) sequentially.
          - A nearest-neighbor entanglement block is applied using CZ gates to couple each qubit
            with its adjacent qubit (with periodic boundary conditions).
          - A diagonal entanglement block is applied using CZ gates to couple qubits in a staggered
            pattern (e.g., qubits 0 and 5, 1 and 6, etc.) to capture long-range correlations.
          - A fixed cyclic permutation of the qubit register is then executed using SWAP gates,
            enhancing cross-feature interactions between layers.

        Args:
            x (np.ndarray): An 80-dimensional input data sample (shape: (80,)).
        """
        # Iterate over each of the 8 layers
        for layer in range(self.num_layers):
            # Data encoding via single-qubit rotations for each qubit
            for qubit in range(self.n_qubits):
                # Calculate the corresponding feature index for this layer and qubit
                feature_index: int = 10 * layer + qubit
                feature_value: float = x[feature_index]
                
                # Apply the rotations in the specified order: RX, then RZ, then RY
                qml.RX(phi=self.alpha * feature_value, wires=[qubit])
                qml.RZ(phi=self.beta * feature_value, wires=[qubit])
                qml.RY(phi=self.gamma * feature_value, wires=[qubit])
            
            # Nearest-neighbor entanglement: apply CZ gates between adjacent qubits (cyclic boundary)
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Diagonal entanglement: pair qubits in a staggered manner
            half: int = self.n_qubits // 2
            for qubit in range(half):
                target_qubit: int = qubit + half
                qml.CZ(wires=[qubit, target_qubit])
            
            # Apply the fixed cyclic permutation between layers
            self.apply_cyclic_permutation()
