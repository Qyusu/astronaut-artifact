import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SeedFeatureMap(BaseFeatureMap):
    """
    Enhanced Layered Re-uploading Map with Diagonal Entanglement.

    This feature map divides an 80-dimensional input (obtained via PCA from MNIST data)
    into 10 groups of 8 features. In each of the 8 layers, every qubit is re-encoded with
    a sequence of RX, RY and RZ rotations whose angles are linear functions of the corresponding
    feature. Then, two entanglement blocks are applied: first a ring of CNOT gates that entangles
    nearest neighbors, and second a diagonal (staggered pairing) entanglement using CZ gates to
    capture long-range correlations. Between layers, a fixed permutation schedule is applied
    via SWAP gates to further enhance qubit interactions.
    
    Note: Although the design is independent of the number of qubits, it will be executed
    on a 10-qubit simulator, and the input data is expected to have 80 features.
    """

    def __init__(self, n_qubits: int, num_layers: int = 8, gamma: float = np.pi, beta: float = np.pi/2, delta: float = np.pi/3) -> None:
        """
        Initialize the Enhanced Layered Re-uploading Map with Diagonal Entanglement.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the current implementation).
            num_layers (int): Number of layers in the feature map (default: 8).
            gamma (float): Scaling factor for the RX rotation (default: pi).
            beta (float): Scaling factor for the RY rotation (default: pi/2).
            delta (float): Scaling factor for the RZ rotation (default: pi/3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.gamma: float = gamma
        self.beta: float = beta
        self.delta: float = delta
        
        # Define a fixed permutation schedule for each layer as cyclic shifts.
        # For layer i, we perform a cyclic permutation by (i+1) positions.
        self.permutations: List[List[int]] = []
        for i in range(num_layers):
            shift = (i + 1) % n_qubits  # shift amount
            perm = list(range(shift, n_qubits)) + list(range(shift))
            self.permutations.append(perm)

    def apply_permutation(self, perm: List[int]) -> None:
        """
        Apply a permutation on qubit states using SWAP gates based on cycle decomposition.
        Each permutation is defined as a list where the element at index i indicates the new wire
        where the state from wire i should be moved.

        Args:
            perm (List[int]): Permutation mapping for the qubits.
        """
        n: int = len(perm)
        visited: List[bool] = [False] * n
        
        for i in range(n):
            if not visited[i]:
                cycle: List[int] = []
                j: int = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = perm[j]
                if len(cycle) > 1:
                    # For a cycle, perform swaps between the first element and every other element in the cycle.
                    for k in range(1, len(cycle)):
                        qml.SWAP(wires=[cycle[0], cycle[k]])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The circuit is built layer-by-layer. For each layer:
          - Each qubit encodes one of the 80 features (divided into 10 groups of 8) using three rotation gates:
            RX, RY, and RZ with angles gamma*x, beta*x, and delta*x respectively.
          - A ring of CNOT gates entangles nearest neighbors.
          - A diagonal entanglement stage using CZ gates entangles staggered pairs (e.g., qubit 0 with 5, 1 with 6, etc.).
          - A fixed permutation is applied via SWAP gates to reshuffle the qubits between layers.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Loop over each layer in the feature map
        for layer in range(self.num_layers):
            # Data re-uploading via single-qubit rotations
            for qubit in range(self.n_qubits):
                # Map the 80-dimensional feature vector into 10 groups of 8 features
                feature_index: int = 8 * qubit + layer  # layer corresponds to selecting the feature in the group
                feature_value: float = x[feature_index]
                
                # Apply three rotation gates (RX, RY, RZ) with scaling factors
                qml.RX(phi=self.gamma * feature_value, wires=[qubit])
                qml.RY(phi=self.beta * feature_value, wires=[qubit])
                qml.RZ(phi=self.delta * feature_value, wires=[qubit])
            
            # Nearest-neighbor entanglement: ring of CNOT gates
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
            
            # Diagonal entanglement: staggered pairing with CZ gates
            half: int = self.n_qubits // 2
            for qubit in range(half):
                target_qubit: int = qubit + half
                qml.CZ(wires=[qubit, target_qubit])
            
            # Apply a fixed permutation schedule to reshuffle qubit states between layers
            self.apply_permutation(self.permutations[layer])
