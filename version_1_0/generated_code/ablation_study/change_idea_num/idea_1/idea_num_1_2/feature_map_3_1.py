import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class VarianceScaledRepeatedTripleEntanglerMap(BaseFeatureMap):
    """
    Variance-Scaled Repeated Triple Entangler Map feature map.

    This feature map dynamically groups an 80-dimensional PCA-reduced input into 10 qubit-specific blocks,
    and within each block computes weighted linear combinations of features using fixed weights (derived from the
    principal eigenvector of the local covariance matrix) to emphasize important features.

    For each qubit i, the operations are performed as follows:
      1. An initial Rx rotation with angle = 2π * (weighted sum over D^(1))/(σ^(1)+ε).
      2. An entanglement block consisting of three RZZ gates:
           - Nearest-neighbor (qubit i and (i+1)%n_qubits) using D^(3c): angle = 2π * (weighted sum over D^(3c))/(σ^(3c)+ε).
           - Next-nearest-neighbor (qubit i and (i+2)%n_qubits) using D^(3b): angle = 2π * (weighted sum over D^(3b))/(σ^(3b)+ε).
           - Next-next-nearest-neighbor (qubit i and (i+3)%n_qubits) using D^(3a): angle = 2π * (weighted sum over D^(3a))/(σ^(3a)+ε).
      3. A terminal Ry rotation with angle = 2π * (weighted sum over D^(2))/(σ^(2)+ε).

    The complete block is repeated a specified number of times (default 2) to reinforce both local and global feature correlations.

    By default, each qubit is assumed to be assigned a block of 8 features, partitioned as follows:
      - D^(1): first 2 features (indices 8*i, 8*i+1).
      - D^(3c): next 2 features (indices 8*i+2, 8*i+3).
      - D^(3b): next 1 feature (index 8*i+4).
      - D^(3a): next 1 feature (index 8*i+5).
      - D^(2): last 2 features (indices 8*i+6, 8*i+7).

    Default weights for each group are set to 1.0 and normalization factors (σ) are set to 1.0, with a small
    regularization constant ε added for numerical stability.
    """

    def __init__(self, n_qubits: int = 10, reps: int = 2, epsilon: float = 1e-6,
                 d1: list = None, d2: list = None,
                 d3a: list = None, d3b: list = None, d3c: list = None,
                 w1: list = None, w2: list = None,
                 w3a: list = None, w3b: list = None, w3c: list = None,
                 sigma1: list = None, sigma2: list = None,
                 sigma3a: list = None, sigma3b: list = None, sigma3c: list = None) -> None:
        """
        Initialize the Variance-Scaled Repeated Triple Entangler Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            reps (int, optional): Number of repetitions of the entire block. Default is 2.
            epsilon (float, optional): Small regularization constant for numerical stability. Default is 1e-6.
            d1 (list, optional): List of lists with feature indices for the Rx rotation (Group D^(1)) for each qubit.
            d2 (list, optional): List of lists with feature indices for the Ry rotation (Group D^(2)) for each qubit.
            d3a (list, optional): List of lists with feature indices for the next-next-nearest neighbor RZZ (Group D^(3a)).
            d3b (list, optional): List of lists with feature indices for the next-nearest neighbor RZZ (Group D^(3b)).
            d3c (list, optional): List of lists with feature indices for the nearest neighbor RZZ (Group D^(3c)).
            w1 (list, optional): Weight vectors for group D^(1) for each qubit.
            w2 (list, optional): Weight vectors for group D^(2) for each qubit.
            w3a (list, optional): Weight vectors for group D^(3a) for each qubit.
            w3b (list, optional): Weight vectors for group D^(3b) for each qubit.
            w3c (list, optional): Weight vectors for group D^(3c) for each qubit.
            sigma1 (list, optional): Normalization factors for group D^(1) for each qubit.
            sigma2 (list, optional): Normalization factors for group D^(2) for each qubit.
            sigma3a (list, optional): Normalization factors for group D^(3a) for each qubit.
            sigma3b (list, optional): Normalization factors for group D^(3b) for each qubit.
            sigma3c (list, optional): Normalization factors for group D^(3c) for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.epsilon = epsilon

        # Default grouping: assume each qubit is assigned 8 features from a PCA-reduced 80-dim vector.
        # For qubit i, features indices range from 8*i to 8*i+7.
        # Partition as follows:
        #   D^(1): indices 8*i, 8*i+1 (2 features)
        #   D^(3c): indices 8*i+2, 8*i+3 (2 features)
        #   D^(3b): index 8*i+4 (1 feature)
        #   D^(3a): index 8*i+5 (1 feature)
        #   D^(2): indices 8*i+6, 8*i+7 (2 features)
        if d1 is None:
            self.d1 = [[8 * i + j for j in range(0, 2)] for i in range(n_qubits)]
        else:
            self.d1 = d1

        if d3c is None:
            self.d3c = [[8 * i + j for j in range(2, 4)] for i in range(n_qubits)]
        else:
            self.d3c = d3c

        if d3b is None:
            self.d3b = [[8 * i + 4] for i in range(n_qubits)]
        else:
            self.d3b = d3b

        if d3a is None:
            self.d3a = [[8 * i + 5] for i in range(n_qubits)]
        else:
            self.d3a = d3a

        if d2 is None:
            self.d2 = [[8 * i + j for j in range(6, 8)] for i in range(n_qubits)]
        else:
            self.d2 = d2

        # Default weights: set to 1.0 for all features in their respective groups.
        if w1 is None:
            self.w1 = [[1.0, 1.0] for _ in range(n_qubits)]
        else:
            self.w1 = w1

        if w3c is None:
            self.w3c = [[1.0, 1.0] for _ in range(n_qubits)]
        else:
            self.w3c = w3c

        if w3b is None:
            self.w3b = [[1.0] for _ in range(n_qubits)]
        else:
            self.w3b = w3b

        if w3a is None:
            self.w3a = [[1.0] for _ in range(n_qubits)]
        else:
            self.w3a = w3a

        if w2 is None:
            self.w2 = [[1.0, 1.0] for _ in range(n_qubits)]
        else:
            self.w2 = w2

        # Default normalization factors: set to 1.0 for each qubit in each group.
        if sigma1 is None:
            self.sigma1 = [1.0 for _ in range(n_qubits)]
        else:
            self.sigma1 = sigma1

        if sigma3c is None:
            self.sigma3c = [1.0 for _ in range(n_qubits)]
        else:
            self.sigma3c = sigma3c

        if sigma3b is None:
            self.sigma3b = [1.0 for _ in range(n_qubits)]
        else:
            self.sigma3b = sigma3b

        if sigma3a is None:
            self.sigma3a = [1.0 for _ in range(n_qubits)]
        else:
            self.sigma3a = sigma3a

        if sigma2 is None:
            self.sigma2 = [1.0 for _ in range(n_qubits)]
        else:
            self.sigma2 = sigma2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Variance-Scaled Repeated Triple Entangler Map feature map.

        The input x is expected to be a one-dimensional numpy array with length equal to n_qubits * 8 (default 80 for 10 qubits).
        For each qubit i, the rotation angles are computed as weighted sums of the assigned features, divided by their
        corresponding normalization factors (with epsilon added for stability), and scaled by 2π.

        The sequence for each repetition is as follows:
            1. Apply Rx rotations using group D^(1) and weights w1, normalization sigma1.
            2. Apply three sets of RZZ gates:
                - Nearest-neighbor RZZ between qubit i and (i+1)%n_qubits using group D^(3c), w3c, sigma3c.
                - Next-nearest-neighbor RZZ between qubit i and (i+2)%n_qubits using group D^(3b), w3b, sigma3b.
                - Next-next-nearest-neighbor RZZ between qubit i and (i+3)%n_qubits using group D^(3a), w3a, sigma3a.
            3. Apply Ry rotations using group D^(2) and weights w2, normalization sigma2.

        The entire block is repeated for the specified number of repetitions (reps).

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")
        
        for rep in range(self.reps):
            # Layer 1: Rx rotations on each qubit using group D^(1)
            for qubit in range(self.n_qubits):
                indices = self.d1[qubit]
                weights = self.w1[qubit]
                weighted_sum = np.sum([x[idx] * wt for idx, wt in zip(indices, weights)])
                angle_rx = 2 * np.pi * (weighted_sum / (self.sigma1[qubit] + self.epsilon))
                qml.RX(phi=angle_rx, wires=[qubit])
            
            # Entangler block: three layers of RZZ gates
            for qubit in range(self.n_qubits):
                # Nearest-neighbor RZZ (using group D^(3c)) between qubit and (qubit+1) mod n_qubits
                indices_3c = self.d3c[qubit]
                weights_3c = self.w3c[qubit]
                weighted_sum_3c = np.sum([x[idx] * wt for idx, wt in zip(indices_3c, weights_3c)])
                angle_3c = 2 * np.pi * (weighted_sum_3c / (self.sigma3c[qubit] + self.epsilon))
                next_qubit = (qubit + 1) % self.n_qubits
                qml.IsingZZ(phi=angle_3c, wires=[qubit, next_qubit])
                
                # Next-nearest-neighbor RZZ (using group D^(3b)) between qubit and (qubit+2) mod n_qubits
                indices_3b = self.d3b[qubit]
                weights_3b = self.w3b[qubit]
                weighted_sum_3b = np.sum([x[idx] * wt for idx, wt in zip(indices_3b, weights_3b)])
                angle_3b = 2 * np.pi * (weighted_sum_3b / (self.sigma3b[qubit] + self.epsilon))
                next_next_qubit = (qubit + 2) % self.n_qubits
                qml.IsingZZ(phi=angle_3b, wires=[qubit, next_next_qubit])
                
                # Next-next-nearest-neighbor RZZ (using group D^(3a)) between qubit and (qubit+3) mod n_qubits
                indices_3a = self.d3a[qubit]
                weights_3a = self.w3a[qubit]
                weighted_sum_3a = np.sum([x[idx] * wt for idx, wt in zip(indices_3a, weights_3a)])
                angle_3a = 2 * np.pi * (weighted_sum_3a / (self.sigma3a[qubit] + self.epsilon))
                next_next_next_qubit = (qubit + 3) % self.n_qubits
                qml.IsingZZ(phi=angle_3a, wires=[qubit, next_next_next_qubit])
            
            # Layer 3: Ry rotations on each qubit using group D^(2)
            for qubit in range(self.n_qubits):
                indices = self.d2[qubit]
                weights = self.w2[qubit]
                weighted_sum = np.sum([x[idx] * wt for idx, wt in zip(indices, weights)])
                angle_ry = 2 * np.pi * (weighted_sum / (self.sigma2[qubit] + self.epsilon))
                qml.RY(phi=angle_ry, wires=[qubit])
