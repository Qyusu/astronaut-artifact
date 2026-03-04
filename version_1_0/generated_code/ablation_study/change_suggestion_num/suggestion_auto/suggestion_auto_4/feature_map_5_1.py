import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformSingleGateFullConnectivityFeatureMap(BaseFeatureMap):
    """Uniform Single Gate Full-Connectivity Feature Map.

    This feature map encodes an 80-dimensional input vector across 8 layers on 10 qubits. In each layer,
    each qubit is rotated by a single R_y gate with an angle given by π times the assigned feature value.
    The assignment is determined by a fixed, optimized permutation that remains constant across layers.
    Immediately after the single-qubit rotations in each layer, full connectivity entanglement is applied
    using CZ gates between every pair of qubits. To reduce circuit depth on NISQ devices, these CZ gates
    are scheduled into parallel layers by grouping commuting (non-overlapping) gates.
    
    The overall transformation for layer l (1-indexed) is:
        ∏_{1 ≤ i < j ≤ 10} CZ(i,j) applied in parallel rounds, followed by ∏_{j=1}^{10} R_y(π·x_{p(j)+10·(l-1)}).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, permutation: list = None) -> None:
        """Initialize the Uniform Single Gate Full-Connectivity Feature Map.

        Args:
            n_qubits (int): Number of qubits, default is 10.
            n_layers (int): Number of layers, default is 8 (corresponding to 80 features).
            permutation (list): Fixed permutation for feature assignment. It maps qubit indices to feature indices
                                in each layer. Defaults to an example optimized permutation for 10 qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Set a default permutation if none is provided
        if permutation is None:
            # Example optimized permutation for 10 qubits
            self.permutation = [2, 5, 8, 1, 4, 7, 0, 3, 6, 9]
        else:
            self.permutation = permutation

        # Precompute the parallel entanglement layers (scheduling full connectivity CZ gates)
        # For a complete graph on n qubits (n even), we can schedule in n-1 rounds using round-robin pairing
        self.ent_layers = self._compute_parallel_entanglement_layers(self.n_qubits)

    def _compute_parallel_entanglement_layers(self, n: int) -> list:
        """Compute parallel entanglement layers by grouping non-overlapping CZ gates.

        For a complete graph on n qubits (with n even), the edge-chromatic number is n-1, meaning
        the full set of CZ gates (applied on every distinct pair of qubits) can be partitioned into n-1 rounds,
        with each round containing n/2 disjoint CZ gates that can be applied in parallel.

        Args:
            n (int): Number of qubits.

        Returns:
            list: A list of rounds; each round is a list of tuples (i, j) indicating a CZ gate between qubits i and j.
        """
        players = list(range(n))
        rounds = []
        # There will be n-1 rounds for a complete graph on n nodes (n even)
        for _ in range(n - 1):
            round_pairs = []
            for i in range(n // 2):
                j = n - 1 - i
                round_pairs.append((players[i], players[j]))
            rounds.append(round_pairs)
            # Rotate the players list while keeping the first element fixed (round-robin algorithm)
            players = [players[0]] + [players[-1]] + players[1:-1]
        return rounds

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Single Gate Full-Connectivity Feature Map.

        The 80-dimensional input vector is divided into 8 layers. In each layer (l = 0, 1, ..., 7), for each qubit j (0-indexed),
        an R_y rotation is applied with angle π * x[p(j) + 10*l], where p(j) is the fixed permutation mapping.
        Following the single-qubit rotations, full connectivity entanglement is applied by executing CZ gates
        between every pair of qubits, grouped into parallel layers to reduce circuit depth.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each entry is assumed to be in [0, 1].
        """
        for layer in range(self.n_layers):
            # Apply R_y rotations for the current layer
            for qubit in range(self.n_qubits):
                # Compute the global feature index: permutation mapping plus layer offset
                feature_index = self.permutation[qubit] + layer * self.n_qubits
                feature_val = x[feature_index]
                qml.RY(phi=np.pi * feature_val, wires=[qubit])

            # Apply the full connectivity entanglement layer using the scheduled parallel rounds
            for round_pairs in self.ent_layers:
                for (i, j) in round_pairs:
                    qml.CZ(wires=[i, j])
