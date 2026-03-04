import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Extended Connectivity with Tuned Targeted Entanglement Map

    This feature map segments the 80-dimensional input into 8 fixed, non-overlapping groups of 10 features.
    Each group is mapped onto a dedicated layer of a 10-qubit circuit. In each layer l (l = 0,...,7):
      - Single-qubit rotations are applied with angles computed as (lambda_scaling * π * feature_value),
        using RY if the layer is even and RX if the layer is odd. 
      - Local cyclic entanglement is imposed via CZ gates between neighboring qubits in a ring topology.
      - After layers 2, 4, and 6, an intermediate global entanglement stage is applied by coupling complementary qubits
        (i.e. pairing qubit i with qubit i + n_qubits/2) using a fixed phase ControlledPhaseShift gate.
    Finally, a tuned targeted entanglement stage is executed if a PCA correlation matrix is provided.
    For each pair of qubits with correlation exceeding a threshold tau, an additional ControlledPhaseShift gate is
    applied with phase modulated by lambda_prime.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 correlation_matrix: Optional[np.ndarray] = None) -> None:
        """
        Initialize the Extended Connectivity with Tuned Targeted Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for execution).
            lambda_scaling (float, optional): Scaling factor for rotation angles (λ). Default is 1.0.
            lambda_prime (float, optional): Scaling factor for the targeted entanglement CP gate phases (λ'). Default is 1.0.
            tau (float, optional): Threshold for applying targeted entanglement. Default is 0.5.
            global_cp_phase (float, optional): Fixed phase angle for intermediate global entanglement stages. Default is π/4.
            correlation_matrix (Optional[np.ndarray], optional): Precomputed PCA correlation matrix, expected to be of shape
                                                                 (n_qubits, n_qubits). If provided, used in the tuned targeted entanglement stage.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau: float = tau
        self.global_cp_phase: float = global_cp_phase

        # For non-overlapping segmentation of 80 features into groups of 10
        self.num_layers: int = 8

        if correlation_matrix is not None:
            if correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"correlation_matrix must be of shape ({self.n_qubits}, {self.n_qubits})")
            self.correlation_matrix: Optional[np.ndarray] = correlation_matrix
        else:
            self.correlation_matrix = None

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Extended Connectivity with Tuned Targeted Entanglement Map.

        The 80-dimensional input vector is divided into 8 groups of 10 features. For each layer l (0,...,7):
          - Extract features from indices 10*l to 10*l+9.
          - Apply single-qubit rotations to all qubits:
                * Use RY if l is even.
                * Use RX if l is odd.
            with the rotation angle set to (lambda_scaling * π * feature_value).
          - Impose local cyclic entanglement via CZ gates connecting neighboring qubits in a ring.
          - For layers 2, 4, and 6, insert an intermediate global entanglement stage by applying ControlledPhaseShift
            gates between complementary qubits (pairing qubit i with qubit i + n_qubits/2).
        After executing all layers, if a PCA correlation matrix is provided, perform a tuned targeted entanglement stage:
          - For each pair of qubits (i, j) with correlation exceeding tau, apply a ControlledPhaseShift gate
            with phase = lambda_prime * π * (correlation - tau).

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each value normalized to [0, 1].
        """
        if len(x) != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")

        # Process each of the 8 layers (each corresponding to a group of 10 features)
        for layer in range(self.num_layers):
            # Select rotation gate: even layers use RY, odd layers use RX
            rotation_gate = qml.RY if (layer % 2 == 0) else qml.RX

            # Determine the fixed segment for this layer
            start_idx = layer * 10
            end_idx = start_idx + self.n_qubits  # 10 features per layer
            layer_features = x[start_idx:end_idx]

            # Apply single-qubit rotations based on the features
            for qubit in range(self.n_qubits):
                angle = self.lambda_scaling * np.pi * layer_features[qubit]
                rotation_gate(angle, wires=qubit)

            # Impose local cyclic entanglement with CZ gates between adjacent qubits
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            # Complete the cycle by connecting the last qubit to the first
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Insert intermediate global entanglement stages after layers 2, 4, and 6
            if layer in {2, 4, 6}:
                # For a 10-qubit system, pair qubit i with qubit i + 5
                for i in range(self.n_qubits // 2):
                    j = i + self.n_qubits // 2
                    qml.ControlledPhaseShift(self.global_cp_phase, wires=[i, j])

        # Apply the tuned targeted entanglement stage if a correlation matrix is provided
        if self.correlation_matrix is not None:
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr > self.tau:
                        phase = self.lambda_prime * np.pi * (corr - self.tau)
                        qml.ControlledPhaseShift(phase, wires=[i, j])