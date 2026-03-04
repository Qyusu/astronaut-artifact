import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class SeedFeatureMap(BaseFeatureMap):
    """
    Variance-Enhanced Fixed Overlap Map

    This feature map encodes an 80-dimensional PCA-transformed input by partitioning it into 8 fixed groups of 10 features.
    For groups marked as high variance (as determined offline), a fixed overlap of 2 features with the previous group is
    introduced. Thus, the mapping of feature indices for layer l and qubit i is given by:
        g(l, i) = 10 * l + i - δ_l
    where δ_l = 0 if l == 0 or the layer is not designated for overlap, and δ_l = 2 if l is a high-variance group.
    Each layer is implemented on a 10-qubit circuit, using rotation angles equal to (lambda_scaling * π * feature_value).
    Even-numbered layers employ RY rotations, while odd-numbered layers use RX rotations. Within each layer, a local
    cyclic entanglement is created via CZ gates applied between adjacent qubits (with a final gate closing the ring).

    To integrate local encodings into a global representation, intermediate global entanglement stages are inserted after
    layers 3 and 5. In these stages, qubits are paired (using, e.g., a half-half split) and a fixed controlled-phase
    shift (global_cp_phase) is applied.

    Finally, a targeted entanglement stage leverages a precomputed PCA correlation matrix to selectively insert
    controlled-phase gates between qubits associated with strongly correlated features. The phase for each such gate
    is computed using a fixed piecewise linear grading function with parameters tau_star and lambda_prime.

    Note: Although the feature map design does not depend on the number of qubits, this implementation is intended
    to be executed on a 10-qubit simulator.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 lambda_prime: float = 1.0,
                 tau_star: float = 0.5,
                 global_cp_phase: float = np.pi/4,
                 correlation_matrix: Optional[np.ndarray] = None,
                 overlap_layers: Optional[List[int]] = None) -> None:
        """
        Initialize the Variance-Enhanced Fixed Overlap Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for proper operation).
            lambda_scaling (float, optional): Scaling factor for the rotation angles. Default is 1.0.
            lambda_prime (float, optional): Scaling factor for the targeted entanglement phase. Default is 1.0.
            tau_star (float, optional): Correlation threshold for applying targeted entanglement. Default is 0.5.
            global_cp_phase (float, optional): Fixed phase for the intermediate global entanglement stages. Default is π/4.
            correlation_matrix (Optional[np.ndarray], optional): Precomputed PCA correlation matrix of shape (n_qubits, n_qubits).
            overlap_layers (Optional[List[int]], optional): List of layer indices (1 to 7) where a fixed overlap of 2 features is applied.
                By default, layers [1, 3, 5, 7] are treated as high-variance and receive the overlap.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.lambda_prime: float = lambda_prime
        self.tau_star: float = tau_star
        self.global_cp_phase: float = global_cp_phase
        self.correlation_matrix: Optional[np.ndarray] = correlation_matrix
        # By default, designate layers 1, 3, 5, and 7 (0-indexed layers 1,3,5,7) for overlap
        self.overlap_layers: List[int] = overlap_layers if overlap_layers is not None else [1, 3, 5, 7]
        # The number of layers is fixed to 8 (80 features partitioned into groups of 10)
        self.num_layers: int = 8

    def grading_function(self, corr: float) -> float:
        """
        Fixed piecewise linear grading function for targeted entanglement.

        Args:
            corr (float): The normalized correlation between features.

        Returns:
            float: The graded weight, defined as (corr - tau_star) if corr exceeds tau_star, else 0.
        """
        return corr - self.tau_star if corr > self.tau_star else 0.0

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Variance-Enhanced Fixed Overlap Map feature map.

        The input vector x (of shape (80,)) is partitioned into 8 groups. For each layer l (0 to 7):
          - Determine the effective group offset using δ_l = 2 for layers designated in overlap_layers (except for l = 0) and 0 otherwise.
          - Each qubit i (0 to n_qubits-1) is rotated by an angle = lambda_scaling * π * x[g(l, i)],
            where g(l, i) = 10*l + i - δ_l. Even layers use RY, odd layers use RX.
          - Local cyclic entanglement is induced by applying CZ gates between adjacent qubits and closing the ring.
          - After layers 3 and 5, an intermediate global entanglement stage is introduced by pairing qubits (split in half)
            and applying ControlledPhaseShift with phase global_cp_phase.
        Finally, if a PCA correlation matrix is provided, a targeted entanglement stage is executed:
          - For each qubit pair (i, j) with correlation > tau_star, apply a ControlledPhaseShift gate with phase
            computed as lambda_prime * π multiplied by the graded weight from the grading_function.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each value normalized in [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 dimensions, got {x.shape[0]}.")

        # Process each layer (total of 8 layers)
        for layer in range(self.num_layers):
            # Determine overlap offset δ: force δ = 0 for layer 0; use 2 if the layer is marked for overlap
            delta = 0 if layer == 0 or layer not in self.overlap_layers else 2

            # Apply single-qubit rotations for each qubit using the appropriate axis
            # The mapping from (layer, qubit) to feature index is: index = 10 * layer + qubit - delta
            for qubit in range(self.n_qubits):
                feature_idx = 10 * layer + qubit - delta
                if feature_idx < 0 or feature_idx >= 80:
                    raise ValueError(f"Feature index {feature_idx} out of bounds for input vector of length 80.")

                # Select rotation: even layers use RY, odd layers use RX
                rotation_gate = qml.RY if (layer % 2 == 0) else qml.RX
                angle = self.lambda_scaling * np.pi * x[feature_idx]
                rotation_gate(phi=angle, wires=[qubit])

            # Apply local cyclic entanglement: CZ between adjacent qubits, then close the cycle
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])

            # Introduce intermediate global entanglement stages after layers 3 and 5
            if layer in {3, 5}:
                half = self.n_qubits // 2
                for i in range(half):
                    paired_qubit = i + half
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[i, paired_qubit])

        # Final targeted entanglement stage via the PCA correlation matrix
        if self.correlation_matrix is not None:
            if self.correlation_matrix.shape != (self.n_qubits, self.n_qubits):
                raise ValueError(f"Correlation matrix must have shape ({self.n_qubits}, {self.n_qubits}).")
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    corr = self.correlation_matrix[i, j]
                    if corr > self.tau_star:
                        # Compute phase using the fixed piecewise linear grading function
                        phase = self.lambda_prime * np.pi * self.grading_function(corr)
                        qml.ControlledPhaseShift(phi=phase, wires=[i, j])
