import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedModuloDualEntanglementFeatureMap(BaseFeatureMap):
    """
    Optimized Modulo Dual Entanglement Feature Map.

    This feature map first reorders an 80-dimensional input vector based on PCA eigenvalue magnitudes so that
    the most significant features are uniformly distributed among the qubits. The reordered features are then
    assigned to qubits using a modulo operation such that, in a 10-qubit system, qubit j receives features at
    indices:
         σ[j], σ[j+10], σ[j+20], …
    On each qubit, an alternating sequence of RX and RZ rotation gates is applied. The rotation angle for each
    gate is determined by a fixed linear scaling factor γ_k multiplied by the corresponding feature value.
    Following the local rotations, a two-tier entanglement strategy is implemented. First, a chain entanglement
    layer is applied using cyclic CZ gates connecting adjacent qubits. Second, a skip entanglement layer
    applies CZ gates between qubits separated by one (i.e., qubit j with qubit (j+2) mod 10), thereby enhancing
    global correlations in the encoded quantum state.
    """

    def __init__(self, n_qubits: int = 10, 
                 gamma: np.ndarray = None, 
                 permutation: np.ndarray = None) -> None:
        """
        Initialize the Optimized Modulo Dual Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. The input dimension is assumed to be 80
                and must be divisible by n_qubits.
            gamma (np.ndarray, optional): A 1D numpy array of length (80 // n_qubits) containing the scaling factors
                for the rotation angles. These factors can be chosen proportional to the normalized PCA eigenvalues.
                If None, defaults to an array of ones.
            permutation (np.ndarray, optional): A 1D numpy array of length 80 representing a permutation of feature
                indices, which reorders the features based on PCA eigenvalue magnitudes. If None, a default interleaved
                permutation is computed to uniformly distribute the features among the qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // self.n_qubits

        # Initialize the fixed linear scaling factors (γ_k) for each feature assigned per qubit
        if gamma is None:
            self.gamma = np.ones((self.group_size,))
        else:
            if gamma.shape[0] != self.group_size:
                raise ValueError(f"gamma must be of length {self.group_size} (one coefficient per feature per qubit).")
            self.gamma = gamma

        # Initialize permutation vector to reorder features based on PCA eigenvalue magnitudes
        if permutation is None:
            # Default: an interleaved permutation that uniformly distributes the sorted features
            # Reshape [0, 1, ..., 79] into an array of shape (group_size, n_qubits) and then transpose and flatten
            self.permutation = np.arange(total_features).reshape(self.group_size, self.n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must be of length {total_features}.")
            # Optionally, additional checks for valid permutation can be added
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the Optimized Modulo Dual Entanglement Feature Map.

        The 80-dimensional input vector x is first reordered according to a permutation that prioritizes features
        with higher PCA eigenvalues. The reordered vector is then distributed among the qubits using a modulo
        assignment. On each qubit, an alternating sequence of RX and RZ rotation gates is applied with angles
        computed as γ_k multiplied by the respective feature value. Finally, a dual entanglement layer is applied:
          - A chain entanglement layer using cyclic CZ gates connecting adjacent qubits.
          - A skip entanglement layer using CZ gates connecting qubits separated by one (cyclically).

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Reorder the input vector using the permutation vector
        x_reordered = x[self.permutation]

        # Distribute and encode features on each qubit using an alternating sequence of rotations
        for j in range(self.n_qubits):
            # Each qubit j receives features: x_reordered[j], x_reordered[j+n_qubits], ..., x_reordered[j + (group_size-1)*n_qubits]
            for k in range(self.group_size):
                feature_index = j + self.n_qubits * k
                angle = self.gamma[k] * x_reordered[feature_index]
                # Apply RX for even-indexed rotations and RZ for odd-indexed rotations
                if k % 2 == 0:
                    qml.RX(phi=angle, wires=[j])
                else:
                    qml.RZ(phi=angle, wires=[j])

        # First entanglement layer: chain entanglement using cyclic CZ gates connecting adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Second entanglement layer: skip entanglement using CZ gates connecting qubits separated by one
        for j in range(self.n_qubits):
            skip_qubit = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, skip_qubit])
