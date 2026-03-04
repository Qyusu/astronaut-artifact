import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Fixed Non-Overlapping Correlation-Calibrated Feature Map

    In this design, the 80 PCA-derived features are split into 8 fixed, non-overlapping groups of 10 features each.
    Each group is assigned to a distinct layer of a 10-qubit circuit. In layer l (l = 0,...,7), every qubit is rotated
    by an angle of (lambda_scaling * π * feature value), with even-indexed layers using RY rotations and odd-indexed
    layers using RX rotations. A local cyclic entanglement is then established within each layer via CZ gates. To
    integrate the local encodings across layers, intermediate global entanglement stages are introduced after layers 2,
    4, and 6 using ControlledPhaseShift gates. Finally, if a precomputed PCA correlation matrix is provided, a
    targeted entanglement stage applies additional ControlledPhaseShift (CP) gates between every pair of qubits (i, j)
    for which the correlation C_ij exceeds a threshold tau. The CP gate is applied with a phase of
      lambda_prime * π * (C_ij - tau).
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 correlation_matrix: Optional[np.ndarray] = None) -> None:
        """
        Initialize the Fixed Non-Overlapping Correlation-Calibrated Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for this implementation).
            lambda_scaling (float, optional): Scaling factor (λ) for the rotation angles. Default is 1.0.
            lambda_prime (float, optional): Scaling factor (λ') for modulating the CP gate phases in the final stage. Default is 1.0.
            tau (float, optional): Correlation threshold (τ) for applying targeted entanglement. Default is 0.5.
            global_cp_phase (float, optional): Phase angle for intermediate global entanglement stages. Default is π/4.
            correlation_matrix (np.ndarray, optional): Precomputed PCA correlation matrix of shape (n_qubits, n_qubits).
                For each pair (i,j) with correlation greater than tau, a CP gate with phase lambda_prime * π * (C_ij - tau) is applied.
                If not provided, the targeted entanglement stage is skipped.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau: float = tau
        self.global_cp_phase: float = global_cp_phase

        # With 80 features divided into groups of 10, we have 8 layers.
        self.num_layers: int = 8

        # Validate or set the correlation matrix
        if correlation_matrix is not None:
            if correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"correlation_matrix must be of shape ({self.n_qubits}, {self.n_qubits})")
            self.correlation_matrix: np.ndarray = correlation_matrix
        else:
            self.correlation_matrix = None

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Fixed Non-Overlapping Correlation-Calibrated Feature Map.

        The 80-dimensional input vector is divided into 8 groups of 10 features. For each layer l (0 to 7):
          - Each qubit q (0 to 9) is rotated by an angle given by lambda_scaling * π * (feature value) using:
              RY if l is even; RX if l is odd.
          - A local cyclic entanglement is applied via CZ gates between adjacent qubits (with wrap-around).
          - After layers 2, 4, and 6, an intermediate global entanglement stage is inserted using CP gates
            (ControlledPhaseShift) among a chosen subset of qubits (e.g., even-indexed qubits).
        Finally, if a PCA correlation matrix is provided, a targeted entanglement stage applies additional CP
        gates between qubit pairs (i, j) for which the correlation exceeds tau. The phase for each such gate is
        lambda_prime * π * (correlation - tau).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")

        # Loop through each of the 8 layers
        for layer in range(self.num_layers):
            # Choose rotation type: even-indexed layers use RY; odd-indexed layers use RX
            rotation_gate = qml.RY if (layer % 2 == 0) else qml.RX
            
            # Extract the fixed group of 10 features for this layer
            start_idx = layer * self.n_qubits
            group = x[start_idx:start_idx + self.n_qubits]
            
            # Apply single-qubit rotations on all qubits
            for qubit in range(self.n_qubits):
                angle = self.lambda_scaling * np.pi * group[qubit]
                rotation_gate(phi=angle, wires=[qubit])
            
            # Apply local cyclic entanglement: CZ between each qubit and its neighbor (wrap-around at the end)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Insert intermediate global entanglement stages after layers 2, 4, and 6
            if layer in [2, 4, 6]:
                # For global entanglement, select a subset of qubits, e.g., even-indexed qubits
                global_wires = [wire for wire in range(self.n_qubits) if wire % 2 == 0]
                # Sequentially connect the selected qubits with ControlledPhaseShift gates
                for idx in range(len(global_wires)):
                    current_wire = global_wires[idx]
                    next_wire = global_wires[(idx + 1) % len(global_wires)]
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[current_wire, next_wire])

        # Final targeted entanglement stage based on the PCA correlation matrix
        if self.correlation_matrix is not None:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr > self.tau:
                        # Calculate the phase modulation based on the excess correlation over tau
                        phase = self.lambda_prime * np.pi * (corr - self.tau)
                        qml.ControlledPhaseShift(phi=phase, wires=[i, j])
