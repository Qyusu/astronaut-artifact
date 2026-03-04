import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingPermutationsCompositeBlockFullConnectivityFeatureMap(BaseFeatureMap):
    """Alternating Permutations Composite Block Full-Connectivity Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector across 8 layers on 10 qubits. In each layer, a
    composite encoding block is applied to every qubit: an R_y rotation with angle π·x followed by an R_x rotation
    with angle 1.5π·x. The ordering of the features on the qubits is determined by an alternating fixed permutation:
    permutation A for odd layers and permutation B for even layers, thereby introducing redundancy and enhanced feature
    dispersion. After the composite encoding in each layer, a hybrid entanglement block is applied. This block
    implements full pairwise CZ gates divided into two sequential sub-layers to maximize inter-qubit correlations while
    mitigating concurrent gate interference.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, permutation_a: list = None, permutation_b: list = None) -> None:
        """Initialize the Alternating Permutations Composite Block Full-Connectivity Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this feature map it defaults to 10.
            n_layers (int): Number of layers. Defaults to 8 (for 80 features partitioned into 8 groups).
            permutation_a (list): Permutation to apply for odd-numbered layers. Defaults to identity [0,1,...,9].
            permutation_b (list): Permutation to apply for even-numbered layers. Defaults to [1,0,3,2,5,4,7,6,9,8].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Set default permutations if none provided
        if permutation_a is None:
            self.permutation_a = list(range(n_qubits))  # Identity permutation
        else:
            self.permutation_a = permutation_a

        if permutation_b is None:
            self.permutation_b = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8]  # A predefined alternative permutation
        else:
            self.permutation_b = permutation_b

        # Precompute the hybrid entanglement sub-layers by partitioning the full set of CZ gates into two groups
        self.ent_sub_layer1, self.ent_sub_layer2 = self._generate_entanglement_sublayers(self.n_qubits)

    def _generate_entanglement_sublayers(self, n: int) -> tuple:
        """Generate two sub-layers of CZ gates implementing full connectivity.

        This function first computes all unique qubit pairs (i,j) with i < j for full connectivity among n qubits and then
        partitions them into two groups by alternately assigning each gate.

        Args:
            n (int): Number of qubits.

        Returns:
            tuple: Two lists of tuples (each tuple is a pair of qubit indices) corresponding to the two sub-layers.
        """
        all_edges = []
        for i in range(n):
            for j in range(i + 1, n):
                all_edges.append((i, j))

        sub_layer1 = []
        sub_layer2 = []
        for idx, edge in enumerate(all_edges):
            if idx % 2 == 0:
                sub_layer1.append(edge)
            else:
                sub_layer2.append(edge)

        return sub_layer1, sub_layer2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Permutations Composite Block Full-Connectivity Feature Map.

        The 80-dimensional input x is partitioned into 8 layers, with each layer encoding 10 features onto 10 qubits.
        In layer l (1-indexed):
          - A fixed permutation is applied: permutation A if l is odd, permutation B if l is even.
          - Each qubit j undergoes a composite encoding block:
                R_y(π · x_{q(l,j)}) followed by R_x(1.5π · x_{q(l,j)}),
            where q(l,j) indexes the feature based on the selected permutation.
          - A hybrid entanglement layer is then applied by executing full pairwise CZ gates in two sequential sub-layers.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Each value is assumed to be in [0, 1].
        """
        # Loop over each layer.
        for l in range(self.n_layers):
            # Select the appropriate permutation based on the layer index (1-indexed):
            # Use permutation A for odd layers, B for even layers
            permutation = self.permutation_a if (l + 1) % 2 == 1 else self.permutation_b

            # Apply the composite encoding block on each qubit
            for qubit in range(self.n_qubits):
                # Calculate the global feature index for the current layer and qubit based on the permutation
                global_index = l * self.n_qubits + permutation[qubit]
                feature_val = x[global_index]

                # Composite encoding: first R_y rotation then R_x rotation
                qml.RY(phi=np.pi * feature_val, wires=[qubit])
                qml.RX(phi=1.5 * np.pi * feature_val, wires=[qubit])

            # Apply the hybrid entanglement layer in two sequential sub-layers
            # First sub-layer of CZ gates
            for (i, j) in self.ent_sub_layer1:
                qml.CZ(wires=[i, j])
            # Second sub-layer of CZ gates
            for (i, j) in self.ent_sub_layer2:
                qml.CZ(wires=[i, j])
