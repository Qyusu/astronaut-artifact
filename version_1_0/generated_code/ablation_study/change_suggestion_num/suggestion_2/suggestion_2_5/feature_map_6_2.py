import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Streamlined Mid-Circuit Targeted Global Map

    This feature map partitions the 80-dimensional PCA input into 8 fixed groups of 10 features each, each mapping to a dedicated
    layer on a 10-qubit circuit. For each layer l (from 0 to 7), every qubit is rotated by an angle equal to (lambda_scaling * π * x),
    where the rotation axis alternates: RY for even-indexed layers and RX for odd-indexed layers. 

    After the rotations in each layer, local entanglement is introduced by applying CZ gates in a ring topology (i.e., between
    qubits 0→1, 1→2, …, 8→9, and 9→0).

    Two additional entanglement stages are then applied:
      - A targeted entanglement phase immediately after layer 4 that selectively applies ControlledPhaseShift (CP) gates based
        on a precomputed PCA correlation matrix and an adaptive threshold tau.
      - A global entanglement phase after layer 6 that consolidates long-range interactions by entangling qubits in complementary
        pairs.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 correlation_matrix: Optional[np.ndarray] = None) -> None:
        """
        Initialize the Streamlined Mid-Circuit Targeted Global Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this implementation).
            lambda_scaling (float, optional): Scaling factor for rotation angles (λ). Default is 1.0.
            lambda_prime (float, optional): Scaling factor for modulating the CP gate phases (λ'). Default is 1.0.
            tau (float, optional): Threshold for the targeted entanglement stage. Default is 0.5.
            global_cp_phase (float, optional): Fixed phase angle for the global entanglement stage. Default is π/4.
            correlation_matrix (np.ndarray, optional): Precomputed PCA correlation matrix of shape (n_qubits, n_qubits).
                When provided, for each pair (i, j) with correlation greater than tau, a CP gate is applied with phase
                lambda_prime * π * (C_ij - tau).
                If not provided, the targeted entanglement stage is skipped.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau: float = tau
        self.global_cp_phase: float = global_cp_phase

        # Since 80 features are partitioned into groups of n_qubits features each,
        # the number of layers is fixed to 8 for an 80-dimensional input
        self.num_layers: int = 8

        # Validate or store the correlation matrix
        if correlation_matrix is not None:
            if correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"correlation_matrix must be of shape ({self.n_qubits}, {self.n_qubits})")
            self.correlation_matrix: Optional[np.ndarray] = correlation_matrix
        else:
            self.correlation_matrix = None

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Streamlined Mid-Circuit Targeted Global Map.

        The 80-dimensional input vector is split into 8 groups of 10 features. For each layer l (0 to 7):
          - Each qubit q (0 to 9) is rotated by an angle: lambda_scaling * π * feature_value, using RY if l is even and RX if l is odd.
          - Local entanglement is introduced with CZ gates applied in a ring topology: from qubit 0→1, 1→2, …, 8→9, and 9→0.
          - After layer 4, a targeted entanglement stage is applied if a correlation matrix is provided:
                For every qubit pair (i, j) with correlation above tau, a ControlledPhaseShift gate is applied with phase
                lambda_prime * π * (correlation - tau).
          - After layer 6, a global entanglement stage consolidates long-range interactions by applying ControlledPhaseShift
                gates between qubits in complementary pairs (i and i + n_qubits/2).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")

        # Loop over each layer
        for layer in range(self.num_layers):
            # Choose rotation axis: even layers use RY, odd layers use RX
            rotation_gate = qml.RY if (layer % 2 == 0) else qml.RX

            # Extract the corresponding group of features (10 features per layer)
            start_idx = layer * self.n_qubits
            group_features = x[start_idx:start_idx + self.n_qubits]

            # Apply single-qubit rotations on all qubits
            for qubit in range(self.n_qubits):
                angle = self.lambda_scaling * np.pi * group_features[qubit]
                rotation_gate(phi=angle, wires=[qubit])

            # Apply local entanglement in a cyclic (ring) topology
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            # Close the ring: connect last qubit back to the first
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # After layer 4, insert the targeted entanglement stage using the PCA correlation matrix
            if layer == 4 and self.correlation_matrix is not None:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        corr = self.correlation_matrix[i, j]
                        if corr > self.tau:
                            phase = self.lambda_prime * np.pi * (corr - self.tau)
                            qml.ControlledPhaseShift(phi=phase, wires=[i, j])

            # After layer 6, insert the global entanglement stage to consolidate long-range interactions
            if layer == 6:
                # Pair qubits in complementary positions: for 10 qubits, pair (0,5), (1,6), (2,7), (3,8), (4,9)
                for i in range(self.n_qubits // 2):
                    j = i + self.n_qubits // 2
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[i, j])
