import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Tiered Hybrid Map with Graded Targeted Entanglement

    This feature map encodes an 80-dimensional PCA-transformed input by partitioning it into 8 strict, non-overlapping
    groups of 10 features. To further exploit high-information content, boundary features that exhibit high variance (as
    determined by offline PCA quantile analysis) are duplicated into the adjoining layer, creating a tiered overlap effect.

    In each of the 8 layers, rotations are applied to 10 qubits with angles computed as (lambda_scaling * π * feature_value).
    Even-numbered layers (0, 2, 4, 6) use RY rotations, while odd-numbered layers (1, 3, 5, 7) use RX rotations.
    Local cyclic entanglement is induced via CZ gates between adjacent qubits (with a gate closing the loop).

    Intermediate global entanglement stages are introduced after layers 2, 4, and 6 by pairing qubits and applying a fixed
    controlled-phase shift (global_cp_phase).

    Finally, a refined targeted entanglement stage leverages a precomputed PCA correlation matrix along with a fixed piecewise
    linear grading function (parameterized by tau_star and lambda_prime) to selectively apply controlled-phase gates between
    qubits featuring strong mutual correlations.

    Optionally, a precomputed vector of PCA component variances (pca_variances) may be provided, along with a variance_threshold.
    When provided, these parameters are used to determine if a boundary feature is high variance and should be duplicated into
    the adjacent layer.

    Note: Although the design does not depend on the number of qubits, this implementation is intended to be executed on a
    10-qubit simulator.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau_star: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 correlation_matrix: Optional[np.ndarray] = None,
                 pca_variances: Optional[np.ndarray] = None,
                 variance_threshold: float = 0.5) -> None:
        """
        Initialize the Tiered Hybrid Map with Graded Targeted Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for proper operation).
            lambda_scaling (float, optional): Scaling factor for rotation angles. Default is 1.0.
            lambda_prime (float, optional): Scaling factor for the targeted entanglement phase. Default is 1.0.
            tau_star (float, optional): Threshold parameter for targeted entanglement. Default is 0.5.
            global_cp_phase (float, optional): Fixed phase for intermediate global entanglement stages. Default is π/4.
            correlation_matrix (Optional[np.ndarray], optional): Precomputed PCA correlation matrix of shape (n_qubits, n_qubits).
            pca_variances (Optional[np.ndarray], optional): Precomputed variances for the 80 PCA features (shape (80,)).
            variance_threshold (float, optional): Variance threshold for boundary duplication. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau_star: float = tau_star
        self.global_cp_phase: float = global_cp_phase
        self.correlation_matrix: Optional[np.ndarray] = correlation_matrix
        self.num_layers: int = 8  # Fixed: 80 features partitioned into 8 groups
        self.pca_variances: Optional[np.ndarray] = pca_variances
        self.variance_threshold: float = variance_threshold

        if self.pca_variances is not None and self.pca_variances.shape[0] != 80:
            raise ValueError(f"pca_variances must have shape (80,), got {self.pca_variances.shape}.")

    def grading_function(self, corr: float) -> float:
        """
        Fixed piecewise linear grading function for targeted entanglement.

        Args:
            corr (float): The normalized correlation between features.

        Returns:
            float: The graded weight, defined as (corr - tau_star) if corr exceeds tau_star, else 0.
        """
        return corr - self.tau_star if corr > self.tau_star else 0.0

    def map_feature_index(self, layer: int, qubit: int) -> int:
        """
        Map the quantum circuit's (layer, qubit) position to the appropriate index of the input feature vector x,
        incorporating tiered overlap at the boundaries when high-variance features are detected.

        For a given layer, features are normally mapped as: index = 10 * layer + qubit.
        However:
          - For layers l > 0, if the previous group’s last feature (index = 10 * l - 1) has a variance above the threshold,
            it is duplicated into the current layer at qubit position 0.
          - For layers l < 7, if the next group’s first feature (index = 10 * (l + 1)) has a variance above the threshold,
            it is duplicated into the current layer at qubit position 9.

        Args:
            layer (int): The current layer (0-indexed, 0 to 7).
            qubit (int): The qubit index within the layer (0 to n_qubits-1).

        Returns:
            int: The index of the feature in the input vector x to be used for rotation.
        """
        # Default mapping without overlap
        base_index = 10 * layer + qubit

        if self.pca_variances is not None:
            # Check for left-boundary duplication (for layers 1 to 7, duplicate previous group's last feature)
            if layer > 0 and qubit == 0:
                prev_boundary = 10 * layer - 1
                if self.pca_variances[prev_boundary] > self.variance_threshold:
                    return prev_boundary
            # Check for right-boundary duplication (for layers 0 to 6, duplicate next group's first feature)
            if layer < 7 and qubit == self.n_qubits - 1:
                next_boundary = 10 * (layer + 1)
                if self.pca_variances[next_boundary] > self.variance_threshold:
                    return next_boundary
        return base_index

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Tiered Hybrid Map with Graded Targeted Entanglement feature map.

        The input vector x (of shape (80,)) is strictly partitioned into 8 groups of 10 features each. For each layer l (0 to 7):
          - The mapping function f(l, i) is applied to determine the feature index for qubit i, possibly duplicating a boundary
            feature if its precomputed variance exceeds the variance_threshold.
          - A rotation is applied to each qubit: even layers use RY and odd layers use RX, with rotation angle = lambda_scaling * π * x[f(l,i)].
          - Local cyclic entanglement is induced by applying CZ gates between adjacent qubits, with a closing gate between the last
            and the first qubit.
          - After layers 2, 4, and 6, an intermediate global entanglement stage is introduced by pairing qubits (first half with second half)
            and applying ControlledPhaseShift with phase global_cp_phase.

        Finally, if a PCA correlation matrix is provided, a targeted entanglement stage is executed:
          - For each qubit pair (i, j) with correlation exceeding tau_star, a ControlledPhaseShift gate is applied with phase computed as
            lambda_prime * π * grading_function(corr).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), where each value is normalized in [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 dimensions, got {x.shape[0]}.")

        # Process each of the 8 layers
        for layer in range(self.num_layers):
            # Apply single-qubit rotations for each of the 10 qubits in the layer
            for qubit in range(self.n_qubits):
                feature_idx = self.map_feature_index(layer, qubit)
                if feature_idx < 0 or feature_idx >= 80:
                    raise ValueError(f"Feature index {feature_idx} out of bounds for input vector of length 80.")
                angle = self.lambda_scaling * np.pi * x[feature_idx]
                # Even-numbered layers use RY; odd-numbered layers use RX
                if layer % 2 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

            # Implement local cyclic entanglement: apply CZ gates between adjacent qubits and close the cycle
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Intermediate global entanglement stages after layers 2, 4, and 6
            if layer in {2, 4, 6}:
                half = self.n_qubits // 2
                for i in range(half):
                    paired_qubit = i + half
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[i, paired_qubit])

        # Final targeted entanglement stage using the PCA correlation matrix
        if self.correlation_matrix is not None:
            if self.correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"Correlation matrix must have shape ({self.n_qubits}, {self.n_qubits}).")
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr > self.tau_star:
                        phase = self.lambda_prime * np.pi * self.grading_function(corr)
                        qml.ControlledPhaseShift(phi=phase, wires=[i, j])
