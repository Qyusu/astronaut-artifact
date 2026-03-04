import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, Callable


class SeedFeatureMap(BaseFeatureMap):
    """
    Optimized Fixed Segmentation with Extended Targeted Connectivity

    This feature map divides an 80-dimensional PCA-transformed input into 8 non-overlapping groups of 10 features.
    Each group is encoded in its own layer on a 10-qubit circuit. In each layer, every qubit is rotated by an angle
    equal to (lambda_scaling * π * feature_value). Even-numbered layers apply RY rotations while odd-numbered layers
    use RX rotations. Then, local cyclic entanglement is induced with CZ gates arranged in a cyclic manner.

    Intermediate global entanglement stages are applied after layers 2, 4, and 6, where qubits are paired (0 with 5,
    1 with 6, etc.) and a controlled phase shift (with fixed phase global_cp_phase) is applied. Finally, an extended
    targeted connectivity stage uses a precomputed PCA correlation matrix to add controlled-phase gates between qubit pairs
    that exhibit high mutual correlation (i.e. correlation > tau_star). Optionally, a grading (weighting) function can
    be provided to continuously scale the controlled-phase angles based on the normalized feature correlations.
    
    Note: This implementation is designed to work on a 10-qubit simulator. The circuit structure is linear and non-trainable.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau_star: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 correlation_matrix: Optional[np.ndarray] = None,
                 weighting_function: Optional[Callable[[float], float]] = None) -> None:
        """
        Initialize the Optimized Fixed Segmentation with Extended Targeted Connectivity feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for proper operation).
            lambda_scaling (float, optional): Scaling factor for rotation angles. Default is 1.0.
            lambda_prime (float, optional): Scaling factor for the targeted connectivity phase. Default is 1.0.
            tau_star (float, optional): Correlation threshold for applying targeted entanglement. Default is 0.5.
            global_cp_phase (float, optional): Fixed phase for intermediate global entanglement stages. Default is π/4.
            correlation_matrix (Optional[np.ndarray], optional): Offline-calibrated PCA correlation matrix of shape (n_qubits, n_qubits).
            weighting_function (Optional[Callable[[float], float]], optional): A function to weight the targeted phase based on correlation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau_star: float = tau_star
        self.global_cp_phase: float = global_cp_phase
        self.correlation_matrix: Optional[np.ndarray] = correlation_matrix
        self.weighting_function: Optional[Callable[[float], float]] = weighting_function

        # Determine the number of layers by dividing total features by group size (group_size = n_qubits)
        # For an 80-dimensional input and 10 qubits, we expect 8 layers.
        self.num_layers: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Optimized Fixed Segmentation with Extended Targeted Connectivity feature map.

        The input vector x (of shape (80,)) is segmented into 8 groups of 10 features. For each layer l (0 to 7):
          - Each qubit i (0 to n_qubits-1) is rotated by an angle = lambda_scaling * π * x[10*l + i].
            Even layers use RY, odd layers use RX.
          - Local cyclic entanglement is induced by applying CZ gates between adjacent qubits and closing the cycle.
          - After layers 2, 4, and 6, a global entanglement stage is applied by pairing qubits (i, i+5) using ControlledPhaseShift.
        Finally, if a PCA correlation matrix is provided, an extended targeted connectivity stage is executed:
          - For each qubit pair (i, j) with correlation > tau_star, a ControlledPhaseShift gate is applied with phase
            computed as lambda_prime * π * (correlation - tau_star), possibly modulated by the weighting function.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each value normalized in [0, 1].
        """
        if x.shape[0] != self.num_layers * self.n_qubits:
            raise ValueError(f"Input feature vector must have {self.num_layers * self.n_qubits} dimensions.")

        # Process each layer separately (8 layers for 80 features)
        for layer in range(self.num_layers):
            # Determine the start index for the current group of features
            group_start = layer * self.n_qubits

            # Select the appropriate rotation gate based on layer parity
            rotation_gate = qml.RY if (layer % 2 == 0) else qml.RX

            # Apply single-qubit rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_idx = group_start + qubit
                angle = self.lambda_scaling * np.pi * x[feature_idx]
                rotation_gate(phi=angle, wires=[qubit])

            # Apply local cyclic entanglement: CZ between adjacent qubits and closing the ring
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Insert intermediate global entanglement stages after layers 2, 4, and 6
            if layer in {2, 4, 6}:
                half = self.n_qubits // 2
                for i in range(half):
                    paired_qubit = i + half
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[i, paired_qubit])

        # Extended targeted connectivity stage using the PCA correlation matrix
        if self.correlation_matrix is not None:
            if self.correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({self.n_qubits}, {self.n_qubits})")
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr > self.tau_star:
                        # Compute phase based on the excess correlation above the threshold
                        phase = self.lambda_prime * np.pi * (corr - self.tau_star)
                        # Optionally modulate the phase using the provided weighting function
                        if self.weighting_function is not None:
                            phase *= self.weighting_function(corr)
                        qml.ControlledPhaseShift(phi=phase, wires=[i, j])

        # Note: Additional optimization and parallelization can be applied externally to further adapt this circuit for NISQ devices.
