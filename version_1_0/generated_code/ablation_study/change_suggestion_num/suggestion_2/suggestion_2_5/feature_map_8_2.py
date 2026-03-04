import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Tiered Targeted Global Entanglement Map

    This feature map divides an 80-dimensional PCA-transformed input into 8 non-overlapping groups of 10 features.
    Each group is encoded in a separate layer on a 10-qubit register. For each layer l (0 to 7):
      - The features x[10*l:10*l+10] are encoded by rotating the qubits using angles given by
        (lambda_scaling * π * x_feature).
        * Even layers use RY rotations.
        * Odd layers use RX rotations.
      - Local cyclic entanglement is applied by using CZ gates between adjacent qubits and closing the cycle.
      - After layers 3 and 5, an intermediate global entanglement stage is introduced by pairing qubits
        (e.g., (0,5), (1,6), etc.) via ControlledPhaseShift gates with a fixed phase (global_cp_phase).

    Finally, if a precomputed PCA correlation matrix is provided, a targeted entanglement stage is applied.
    For each qubit pair (i, j) with correlation exceeding tau_star, an additional ControlledPhaseShift
    gate is applied with phase computed as lambda_prime * π * (correlation - tau_star).

    Note: Error mitigation techniques (dynamic gate calibration, randomized benchmarking, Pauli twirling, etc.)
          are recommended to counteract hardware errors but are not implemented within this circuit.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau_star: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 num_layers: int = 8,
                 correlation_matrix: Optional[np.ndarray] = None) -> None:
        """
        Initialize the Tiered Targeted Global Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for execution).
            lambda_scaling (float, optional): Scaling factor for rotation angles (λ). Default is 1.0.
            lambda_prime (float, optional): Scaling factor for the targeted entanglement phase (λ'). Default is 1.0.
            tau_star (float, optional): Optimized threshold for targeted entanglement. Default is 0.5.
            global_cp_phase (float, optional): Fixed phase for global entanglement stages. Default is π/4.
            num_layers (int, optional): Number of layers (should be 8 to cover 80 features in non-overlapping groups).
                                         Default is 8.
            correlation_matrix (Optional[np.ndarray], optional): Precomputed PCA correlation matrix for targeted entanglement.
                                                                  Expected shape is (n_qubits, n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau_star: float = tau_star
        self.global_cp_phase: float = global_cp_phase
        self.num_layers: int = num_layers

        if correlation_matrix is not None:
            if correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"correlation_matrix must have shape ({self.n_qubits}, {self.n_qubits})")
            self.correlation_matrix: Optional[np.ndarray] = correlation_matrix
        else:
            self.correlation_matrix = None

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Tiered Targeted Global Entanglement Map feature map.

        The 80-dimensional input vector is divided into 8 non-overlapping groups of 10 features.
        For each layer l (0 to 7):
          - The features x[10*l : 10*l+10] are encoded using single-qubit rotations on the 10 qubits.
            * Even layers use RY rotations, odd layers use RX rotations, with rotation angles computed as
              lambda_scaling * π * x_value.
          - Local cyclic entanglement is applied by using CZ gates between adjacent qubits
            and closing the cycle (linking the last qubit back to the first).
          - After layers 3 and 5, an intermediate global entanglement stage is applied by pairing qubits
            (e.g., qubits 0 with 5, 1 with 6, etc.) via ControlledPhaseShift gates with a fixed phase (global_cp_phase).
        After all layers, if a PCA correlation matrix is provided, a targeted entanglement stage is applied:
          - For each pair of qubits (i, j) with correlation > tau_star, a ControlledPhaseShift gate is added with
            phase = lambda_prime * π * (correlation - tau_star).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element in [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")

        # Process each of the 8 layers corresponding to 8 groups of 10 features
        for layer in range(self.num_layers):
            start_idx = 10 * layer
            # Choose rotation gate: even layers use RY, odd layers use RX
            rotation_gate = qml.RY if (layer % 2 == 0) else qml.RX
            
            # Apply rotations for the 10 qubits using the corresponding features
            for qubit in range(self.n_qubits):
                feature_idx = start_idx + qubit
                angle = self.lambda_scaling * np.pi * x[feature_idx]
                rotation_gate(phi=angle, wires=[qubit])

            # Apply local cyclic entanglement: CZ gates between adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            # Close the cycle
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Insert intermediate global entanglement stages after layers 3 and 5
            if layer in {3, 5}:
                half = self.n_qubits // 2
                for i in range(half):
                    j = i + half
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[i, j])

        # Apply the refined targeted entanglement stage if a correlation matrix is provided
        if self.correlation_matrix is not None:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr > self.tau_star:
                        phase = self.lambda_prime * np.pi * (corr - self.tau_star)
                        qml.ControlledPhaseShift(phi=phase, wires=[i, j])

        # Note: Additional error mitigation techniques such as dynamic gate calibration, randomized benchmarking,
        # and Pauli twirling are recommended to mitigate hardware errors, but they are not implemented within this circuit.
