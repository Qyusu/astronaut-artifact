import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveCompositeEncodingFullConnectivityFeatureMap(BaseFeatureMap):
    """Adaptive Composite Encoding Full-Connectivity Feature Map.

    This feature map first normalizes the 80-dimensional PCA-reduced input features using a fixed, non-trainable
    min-max scaling. The normalized features are partitioned into 8 layers, each encoding 10 features onto 10 qubits.
    In each layer l (1-indexed), a composite encoding block is applied on every qubit:
      - An R_y rotation with an angle of π × (1 + 0.1 × (l-1)) × feature_value, followed by
      - An R_x rotation with an angle of π × (1 + 0.05 × (l-1)) × feature_value.
    The assignment of features to qubits is done by an alternating permutation strategy: odd-numbered layers use
    permutation P1 while even-numbered layers use permutation P2. Finally, a full connectivity entanglement block
    is applied using a hybrid sequential-parallel scheduling of CZ gates optimized for circuit depth and noise resilience.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, p1: list = None, p2: list = None) -> None:
        """Initialize the Adaptive Composite Encoding Full-Connectivity Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers. Default is 8.
            p1 (list): Permutation for odd layers (1-indexed odd layers). Default is identity permutation [0,1,...,9].
            p2 (list): Permutation for even layers. Default is [1,0,3,2,5,4,7,6,9,8].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        
        # Set default permutations if none are provided
        if p1 is None:
            self.p1 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # Identity permutation for odd layers
        else:
            self.p1 = p1

        if p2 is None:
            self.p2 = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8]  # Custom permutation for even layers
        else:
            self.p2 = p2
        
        # Pre-calculate the CZ gate rounds using an optimized round-robin scheduling
        self.cz_rounds = self._generate_cz_rounds(self.n_qubits)

    def _generate_cz_rounds(self, n: int) -> list:
        """Generate an optimized parallel scheduling of CZ gates for full connectivity on n qubits.
        This uses a round-robin algorithm to partition the complete graph K_n into n-1 rounds, where each round
        contains gates that act on disjoint sets of qubits.

        Args:
            n (int): Number of qubits (assumed to be even).

        Returns:
            list: A list of rounds, with each round being a list of tuples representing qubit pairs.
        """
        rounds = []
        players = list(range(n))
        for _ in range(n - 1):
            pairs = []
            for i in range(n // 2):
                pairs.append((players[i], players[n - 1 - i]))
            rounds.append(pairs)
            # Rotate players while fixing the first element
            players = [players[0]] + [players[-1]] + players[1:-1]
        return rounds

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Composite Encoding Full-Connectivity Feature Map.

        The 80-dimensional input x is first normalized via fixed min-max scaling. It is then partitioned into 8 layers, each
        of which encodes 10 features onto 10 qubits. In each layer l (where l ranges from 1 to 8):
          - A predetermined permutation is applied: P1 for odd layers and P2 for even layers.
          - For each qubit j, a composite encoding is performed by applying an R_y rotation followed by an R_x rotation.
            The rotation angles are scaled adaptively based on the layer index:
                * R_y: φ = π × (1 + 0.1 × (l-1)) × x’,
                * R_x: φ = π × (1 + 0.05 × (l-1)) × x’,
            where x’ is the normalized feature value assigned to the qubit.
          - A full connectivity entanglement block is then applied using an optimized parallel scheduling of CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Fixed non-trainable normalization (min-max scaling)
        x_min = np.min(x)
        x_max = np.max(x)
        if x_max - x_min > 0:
            normalized_x = (x - x_min) / (x_max - x_min)
        else:
            normalized_x = x

        # Partition the normalized input into n_layers each with n_qubits features
        for l in range(self.n_layers):
            # Adaptive scaling factors for the current layer (using l starting at 0 corresponds to layer 1)
            scaling_ry = np.pi * (1 + 0.1 * l)
            scaling_rx = np.pi * (1 + 0.05 * l)
            
            # Select permutation based on layer: odd-numbered layers (l+1 odd) use p1; even-numbered layers use p2
            if (l + 1) % 2 == 1:
                permutation = self.p1
            else:
                permutation = self.p2
            
            # Apply composite encoding block on each qubit
            for qubit in range(self.n_qubits):
                # Global feature index based on layer partition and permutation
                global_index = l * self.n_qubits + permutation[qubit]
                feature_val = normalized_x[global_index]
                
                # First apply R_y rotation then R_x rotation with adaptive scaling
                qml.RY(phi=scaling_ry * feature_val, wires=[qubit])
                qml.RX(phi=scaling_rx * feature_val, wires=[qubit])
            
            # Apply full connectivity entanglement using a hybrid sequential-parallel CZ gate scheduling
            for parallel_round in self.cz_rounds:
                for (i, j) in parallel_round:
                    qml.CZ(wires=[i, j])
