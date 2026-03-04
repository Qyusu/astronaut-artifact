import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Moderately Overlapping Enhanced Global Map

    This feature map encodes an 80-dimensional PCA-preprocessed input using an adaptive sliding window
    with a moderate (50%) overlap. The 80 features are mapped into 15 layers. For each layer l (l = 0,...,14),
    features from indices s(l) to s(l)+9 are used, where s(l) is defined as 5*l (0-indexed).

    In every layer, each of the 10 qubits is rotated by an angle computed as (lambda_scaling * π * feature_value),
    with the rotation axis chosen as RY for even-numbered layers and RX for odd-numbered layers. Following the
    rotations, local entanglement is achieved via a cyclic pattern of CZ gates applied between neighboring qubits,
    forming a ring topology. 

    Intermediate global entanglement stages are introduced after layers 3, 7, and 11. In each of these stages,
    a fixed ControlledPhaseShift (CP) gate with phase 'global_cp_phase' is applied between complementary qubits
    (i.e. pairing qubit i with qubit i + n_qubits/2), thereby promoting robust long-range correlations.

    After all 15 layers, a targeted entanglement stage is applied when a precomputed PCA correlation matrix is provided.
    In this stage, for every qubit pair with a correlation exceeding a threshold 'tau', an additional CP gate is
    applied with a phase modulated by 'lambda_prime'.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 correlation_matrix: Optional[np.ndarray] = None) -> None:
        """
        Initialize the Moderately Overlapping Enhanced Global Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for execution).
            lambda_scaling (float, optional): Scaling factor for rotation angles (λ). Default is 1.0.
            lambda_prime (float, optional): Scaling factor for the targeted entanglement CP gate phases (λ'). Default is 1.0.
            tau (float, optional): Threshold for applying targeted entanglement. Default is 0.5.
            global_cp_phase (float, optional): Fixed phase angle for the global entanglement stages. Default is π/4.
            correlation_matrix (np.ndarray, optional): Precomputed PCA correlation matrix with shape (n_qubits, n_qubits).
                If provided, used in the targeted entanglement stage; otherwise, that stage is skipped.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau: float = tau
        self.global_cp_phase: float = global_cp_phase

        # There are 15 layers as derived from the sliding window scheme (l = 0,...,14)
        self.num_layers: int = 15

        # Validate and store the correlation matrix if provided
        if correlation_matrix is not None:
            if correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"correlation_matrix must be of shape ({self.n_qubits}, {self.n_qubits})")
            self.correlation_matrix: Optional[np.ndarray] = correlation_matrix
        else:
            self.correlation_matrix = None

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Moderately Overlapping Enhanced Global Map.

        The 80-dimensional input vector is encoded using a sliding window of size 10 with a stride of 5, resulting in 15 layers.
        For each layer l:
          - Extract features from index s(l) = 5*l to s(l)+9 (using 0-indexing).
          - Apply single-qubit rotations on all qubits using RY (if l is even) or RX (if l is odd), with angle = lambda_scaling * π * feature_value.
          - Introduce local entanglement via a cyclic chain of CZ gates between neighboring qubits (0→1, 1→2, …, 8→9, and 9→0).
          - For layers 3, 7, and 11, an intermediate global entanglement stage is inserted,
            where CP gates (ControlledPhaseShift) are applied between complementary qubits
            (i.e. pairing qubit i with qubit i + n_qubits/2) using a fixed phase global_cp_phase.
        After all layers, if a correlation matrix is provided, a targeted entanglement stage is applied.
        In that stage, for each qubit pair (i, j) with a correlation exceeding tau,
        a CP gate is applied with phase = lambda_prime * π * (correlation - tau).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with feature values normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")

        # Iterate over each layer
        for layer in range(self.num_layers):
            # Select the rotation gate: RY for even layers, RX for odd layers
            rotation_gate = qml.RY if (layer % 2 == 0) else qml.RX

            # Determine the sliding window for this layer; s(l) is set to 5*l (0-indexed)
            start_idx = 5 * layer
            end_idx = start_idx + self.n_qubits  # window of 10 features
            layer_features = x[start_idx:end_idx]

            # Apply single-qubit rotations to each qubit
            for qubit in range(self.n_qubits):
                angle = self.lambda_scaling * np.pi * layer_features[qubit]
                rotation_gate(phi=angle, wires=[qubit])

            # Apply local entanglement via a cyclic pattern of CZ gates
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            # Close the cycle by connecting the last qubit to the first
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Insert intermediate global entanglement stages after layers 3, 7, and 11
            if layer in {3, 7, 11}:
                # Couple complementary qubits: pairing qubit i with qubit i + (n_qubits // 2)
                for i in range(self.n_qubits // 2):
                    j = i + self.n_qubits // 2
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[i, j])

        # Apply the targeted entanglement stage if a correlation matrix is provided
        if self.correlation_matrix is not None:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr > self.tau:
                        phase = self.lambda_prime * np.pi * (corr - self.tau)
                        qml.ControlledPhaseShift(phi=phase, wires=[i, j])
