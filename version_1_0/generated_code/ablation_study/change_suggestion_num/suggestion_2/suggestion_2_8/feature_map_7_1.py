import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class PerQubitScaledGlobalCompleteGraphFeatureMap(BaseFeatureMap):
    """
    Per-Qubit Scaled Global CompleteGraph Feature Map

    This feature map distributes an 80-dimensional PCA-reduced input evenly across Q qubits via a modulo-based cyclic assignment.
    For each qubit q, the assigned features are sequentially encoded using a fixed rotation sequence (Rz, Rx, Ry).
    The rotation angle for a feature is given by:
            θ = k_q * π * x
    where k_q is a fixed, pre-determined scaling factor unique to qubit q (derived offline).

    After individual qubit encodings, a global complete-graph entanglement layer is applied by interconnecting every pair 
    of qubits with a CNOT gate, thereby capturing all pairwise correlations in the data.

    Feature Assignment:
      For feature i (with i = 0, 1, ..., 79):
          qubit index: q = (i mod Q)  (with Q = n_qubits)
          position index: p = (i // Q) + 1    (using 1-indexing for gate selection)

    Rotation Gate Selection for each feature position p:
          if (p mod 3) == 1: apply Rz
          if (p mod 3) == 2: apply Rx
          if (p mod 3) == 0: apply Ry

    The full operator is defined as:
          U(x) = U_cg ( ⨂_q U_q(x) )
    where U_cg is the complete-graph entanglement:
          U_cg = ∏_{i<j} CNOT(i, j)
    """
    def __init__(self, n_qubits: int, k_vals: Optional[List[float]] = None) -> None:
        """Initialize the feature map with the number of qubits and per-qubit scaling factors.

        Args:
            n_qubits (int): Number of qubits for the quantum circuit (e.g., 10).
            k_vals (Optional[List[float]]): List of scaling factors for each qubit. If None, defaults to 1.0 for all qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if k_vals is None or len(k_vals) != n_qubits:
            # Default scaling factors: all set to 1.0
            self.k_vals: List[float] = [1.0] * n_qubits
        else:
            self.k_vals = k_vals

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map encoding.

        The input x is a pre-normalized 80-dimensional vector. Each feature is assigned to a qubit using:
            qubit = i mod n_qubits
            position p = (i // n_qubits) + 1   (1-indexed)

        For each qubit q, the encoding is performed using a fixed rotation sequence [Rz, Rx, Ry]:
            - If p mod 3 == 1: apply RZ with angle = k_vals[q] * π * x[i]
            - If p mod 3 == 2: apply RX with angle = k_vals[q] * π * x[i]
            - If p mod 3 == 0: apply RY with angle = k_vals[q] * π * x[i]

        After applying the per-qubit rotations, a global complete-graph entanglement layer is applied by executing CNOT gates on every 
        distinct pair of qubits (i, j) with i < j.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80 features

        # Apply individual qubit rotations
        for qubit in range(self.n_qubits):
            p: int = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                angle: float = self.k_vals[qubit] * np.pi * x[idx]
                position: int = p + 1  # 1-indexed position for determining rotation gate
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:  
                    qml.RY(phi=angle, wires=[qubit])
                p += 1

        # Global Complete-Graph Entanglement Layer
        # Apply CNOT gates for every pair (i, j) with i < j
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CNOT(wires=[i, j])
