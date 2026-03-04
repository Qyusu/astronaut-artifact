import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Dynamic Overlap with Data-Driven Targeted Entanglement Map

    This feature map implements a dynamic sliding-window encoding of an 80-dimensional PCA-transformed input.
    The input is segmented into overlapping blocks of 10 features. The starting index for each layer is determined
    by a stride function, which is computed based on the local PCA variance of the block:
      - High-variance regions yield a smaller stride (i.e. larger overlap),
      - Low-variance regions yield a larger stride (i.e. less overlap).

    For each layer l (l = 0,...,11):
      - The block of 10 features (starting at s(l)) is encoded into a 10-qubit register by applying single-qubit rotations
        with angles equal to (lambda_scaling * π * feature value).
        * Even layers use RY rotations.
        * Odd layers use RX rotations.
      - Local cyclic entanglement is imposed via CZ gates connecting consecutive qubits (and finally connecting the last
        qubit back to the first) to capture short-range correlations.
      - After layers 4 and 8, an intermediate global entanglement stage is applied by coupling complementary qubits via
        ControlledPhaseShift gates with a fixed phase.

    Finally, if a precomputed PCA correlation matrix is provided, a targeted entanglement stage is applied after all layers:
      For each pair of qubits with correlation exceeding a threshold (tau), an additional ControlledPhaseShift gate is
      applied with phase modulated by lambda_prime.

    Note: The parameters tau and lambda_prime should be set based on robust statistical analysis of the PCA eigenvalue
          distribution.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 min_stride: int = 1,
                 max_stride: int = 6,
                 num_layers: int = 12,
                 pca_variance: Optional[np.ndarray] = None,
                 correlation_matrix: Optional[np.ndarray] = None) -> None:
        """
        Initialize the Dynamic Overlap with Data-Driven Targeted Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for execution).
            lambda_scaling (float, optional): Scaling factor for rotation angles (λ). Default is 1.0.
            lambda_prime (float, optional): Scaling factor for the targeted entanglement CP gate phases (λ'). Default is 1.0.
            tau (float, optional): Threshold for applying targeted entanglement. Default is 0.5.
            global_cp_phase (float, optional): Fixed phase angle for intermediate global entanglement stages. Default is π/4.
            min_stride (int, optional): Minimum stride value for the sliding-window. Default is 1.
            max_stride (int, optional): Maximum stride value for the sliding-window. Default is 6.
            num_layers (int, optional): Number of layers in the circuit. Default is 12.
            pca_variance (Optional[np.ndarray], optional): A 1D array of length 80 containing the PCA variance for each feature.
                                                             If not provided, it defaults to an array of ones.
            correlation_matrix (Optional[np.ndarray], optional): Precomputed PCA correlation matrix of shape (n_qubits, n_qubits).
                                                                  If provided, it is used in the targeted entanglement stage.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau: float = tau
        self.global_cp_phase: float = global_cp_phase
        self.min_stride: int = min_stride
        self.max_stride: int = max_stride
        self.num_layers: int = num_layers

        # Set PCA variance vector
        if pca_variance is not None:
            if pca_variance.shape != (80,):
                raise ValueError("pca_variance must be a 1D array of length 80.")
            self.pca_variance: np.ndarray = pca_variance
        else:
            self.pca_variance: np.ndarray = np.ones(80)

        # Set correlation matrix
        if correlation_matrix is not None:
            if correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"correlation_matrix must be of shape ({self.n_qubits}, {self.n_qubits})")
            self.correlation_matrix: Optional[np.ndarray] = correlation_matrix
        else:
            self.correlation_matrix = None

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dynamic Overlap with Data-Driven Targeted Entanglement Map.

        The 80-dimensional input vector is encoded over multiple layers using a sliding-window strategy.
        For each layer l (0 to num_layers-1):
          - Determine the starting index s(l) for a block of 10 features using a dynamic stride derived from the 
            local PCA variance (higher variance leads to smaller stride and hence larger overlap).
          - Apply single-qubit rotations to the 10 qubits:
                * RY for even layers
                * RX for odd layers
            with rotation angles computed as (lambda_scaling * π * x[s(l)+i]).
          - Impose local cyclic entanglement by applying CZ gates between adjacent qubits (and between the last and first).
          - Insert a global entanglement stage after layers 4 and 8 by applying ControlledPhaseShift gates between paired qubits.
        After all layers, if a PCA correlation matrix is provided, apply a targeted entanglement stage by adding
        ControlledPhaseShift gates for qubit pairs with correlation exceeding tau.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each value normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")

        # Initialize the starting index for the sliding window
        s = 0
        # Pre-compute global min and max variance for normalization
        var_min = np.min(self.pca_variance)
        var_max = np.max(self.pca_variance)

        for layer in range(self.num_layers):
            # Ensure the block does not exceed the input length
            s_layer = min(s, 80 - self.n_qubits)  # block of 10 features

            # Select rotation gate: even layers use RY, odd layers use RX
            rotation_gate = qml.RY if (layer % 2 == 0) else qml.RX

            # Apply single-qubit rotations for the current block
            for qubit in range(self.n_qubits):
                feature_idx = s_layer + qubit
                angle = self.lambda_scaling * np.pi * x[feature_idx]
                rotation_gate(phi=angle, wires=[qubit])

            # Impose local cyclic entanglement with CZ gates between adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            # Complete the cycle
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Insert intermediate global entanglement stages after layers 4 and 8
            if layer in {4, 8}:
                half = self.n_qubits // 2
                for i in range(half):
                    j = i + half
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[i, j])

            # Update the sliding window starting index using dynamic stride (if not the last layer)
            if layer < self.num_layers - 1:
                # Compute the local average variance for the current block
                block_variance = np.mean(self.pca_variance[s_layer: s_layer + self.n_qubits])
                if var_max != var_min:
                    normalized_var = (block_variance - var_min) / (var_max - var_min)
                else:
                    normalized_var = 0.5
                # High variance -> smaller stride, Low variance -> larger stride
                stride = int(round((self.max_stride - self.min_stride) * (1 - normalized_var) + self.min_stride))
                s += stride

        # Apply the targeted entanglement stage if a correlation matrix is provided
        if self.correlation_matrix is not None:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr > self.tau:
                        phase = self.lambda_prime * np.pi * (corr - self.tau)
                        qml.ControlledPhaseShift(phi=phase, wires=[i, j])
