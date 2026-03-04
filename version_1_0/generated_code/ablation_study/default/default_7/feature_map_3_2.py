import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List, Tuple


class MinMaxProjectionWithControlledGlobalCZEntanglementFeatureMap(BaseFeatureMap):
    """
    MinMax Projection with Controlled Global CZ Entanglement feature map.

    This feature map first applies fixed min–max normalization to the 80-dimensional input to standardize
    the feature ranges. The normalized data is then projected onto 10 qubits using a predetermined,
    non-trainable 10×80 weight matrix F. For each qubit j, the rotation angle is computed as:

        θ_j = 2π * (∑[i=1 to 80] F_{ji} * normalized_x_i)

    where normalized_x_i = (x_i - normalization_min) / (normalization_max - normalization_min).

    After encoding the rotations through an RY gate on each qubit, an intra-block entanglement layer is
    implemented via a CNOT ladder, which entangles adjacent qubits. Finally, a sparse global entanglement
    layer is applied using Controlled‑Z (CZ) gates with a predetermined (controlled) connectivity pattern
    to capture long-range correlations.

    The overall circuit implemented is:

        Φ(x) = E_CZ^(controlled) ( ⨂[j=1 to 10] RY(2π * ∑[i=1 to 80] F_{ji} * x_i) ) |0⟩^(⊗10)
    """
    def __init__(self, 
                 n_qubits: int = 10, 
                 normalization_min: float = 0.0, 
                 normalization_max: float = 1.0, 
                 projection_matrix: Optional[np.ndarray] = None, 
                 global_cz_pairs: Optional[List[Tuple[int, int]]] = None) -> None:
        """
        Initialize the MinMax Projection with Controlled Global CZ Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            normalization_min (float, optional): Minimum value for min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for min–max normalization. Default is 1.0.
            projection_matrix (np.ndarray, optional): A fixed weight matrix of shape (n_qubits, 80) used for projection.
                If None, a random orthonormal matrix is generated.
            global_cz_pairs (List[Tuple[int, int]], optional): List of qubit pairs for applying sparse global CZ entanglement.
                If None, a default pattern is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.normalization_min: float = normalization_min
        self.normalization_max: float = normalization_max

        if self.normalization_max == self.normalization_min:
            raise ValueError("normalization_max and normalization_min must be different.")

        # Validate or generate the projection matrix of shape (n_qubits, 80)
        expected_shape = (self.n_qubits, 80)
        if projection_matrix is None:
            # Generate a random matrix and orthonormalize its rows
            temp = np.random.randn(80, self.n_qubits)  # shape: (80, n_qubits)
            q, _ = np.linalg.qr(temp)  # q has shape: (80, n_qubits) with orthonormal columns
            self.projection_matrix: np.ndarray = q.T.copy()  # shape: (n_qubits, 80)
        else:
            if projection_matrix.shape != expected_shape:
                raise ValueError(f"projection_matrix must have shape {expected_shape}, got {projection_matrix.shape}")
            self.projection_matrix: np.ndarray = projection_matrix

        # Set default global CZ pairs if not provided
        if global_cz_pairs is None:
            # Default sparse pattern: connect qubit 0 with 5 and qubit 1 with 6
            self.global_cz_pairs: List[Tuple[int, int]] = [(0, 5), (1, 6)]
        else:
            self.global_cz_pairs: List[Tuple[int, int]] = global_cz_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the MinMax Projection with Controlled Global CZ Entanglement feature map.

        The circuit:
          1. Applies fixed min–max normalization to the input vector x.
          2. Computes a weighted projection onto the qubits using the weight matrix F.
          3. Applies an RY rotation to each qubit with an angle of 2π times the weighted sum.
          4. Implements a local intra-block entanglement using a CNOT ladder.
          5. Applies a sparse global entanglement layer via CZ gates using predetermined qubit pairs.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # Step 1: Normalize the input features using fixed min–max normalization
        normalized_x = (x - self.normalization_min) / (self.normalization_max - self.normalization_min)

        # Step 2: For each qubit, compute the rotation angle and apply an RY gate
        for qubit in range(self.n_qubits):
            weighted_sum = np.dot(self.projection_matrix[qubit], normalized_x)
            angle = 2 * np.pi * weighted_sum
            qml.RY(phi=angle, wires=[qubit])

        # Step 3: Apply an intra-block entanglement using a CNOT ladder
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])

        # Step 4: Apply sparse global entanglement using Controlled-Z (CZ) gates
        for (q1, q2) in self.global_cz_pairs:
            qml.CZ(wires=[q1, q2])
