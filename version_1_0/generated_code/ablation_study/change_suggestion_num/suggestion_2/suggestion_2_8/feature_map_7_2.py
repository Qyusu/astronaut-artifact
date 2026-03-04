import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class DoubleCyclePerQubitScaledGlobalCompleteGraphFeatureMap(BaseFeatureMap):
    """
    Double Cycle with Per-Qubit Scaling and Global CompleteGraph Entanglement Feature Map

    This feature map encodes an 80-dimensional input distributed across qubits using a modulo-based cyclic assignment.
    It applies two cycles of single-qubit rotations with different rotation orders and scaling factors, interleaved with ring entanglement layers,
    and concludes with a global complete-graph entanglement layer.

    Cycle 1:
      - Each qubit q encodes its assigned features using rotations in the order: Rz, Rx, Ry.
      - The rotation angle is computed as: angle = k_vals_cycle1[q] * π * x
      - A nearest-neighbor (ring) entanglement is applied: for each qubit q, apply CNOT(q, (q+1) mod n_qubits).

    Cycle 2:
      - Each qubit q encodes the same assigned features using an alternate rotation order: Rx, Rz, Ry.
      - The rotation angle is computed as: angle = k_vals_cycle2[q] * π * x
      - A second nearest-neighbor (ring) entanglement is applied, similarly connecting qubits in a ring.

    Finally, a global complete-graph entanglement is applied, where every pair of qubits is connected via a CNOT gate.

    Feature Assignment (for input vector x of length 80):
      For feature index i (0-indexed):
          - Assigned qubit: q = i mod n_qubits
          - Position index: p = (i // n_qubits) + 1   (1-indexed for gate selection)

    The overall unitary operation is given by:
      U(x) = U_cg · U_ring^(2) · (⊗_q U_q^(2)(x)) · U_ring^(1) · (⊗_q U_q^(1)(x))
    """
    def __init__(self, n_qubits: int, 
                 k_vals_cycle1: Optional[List[float]] = None, 
                 k_vals_cycle2: Optional[List[float]] = None) -> None:
        """Initialize the feature map with the number of qubits and per-qubit scaling factors for each cycle.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            k_vals_cycle1 (Optional[List[float]]): Scaling factors for cycle 1 rotations per qubit. If None, defaults to 1.0 for all.
            k_vals_cycle2 (Optional[List[float]]): Scaling factors for cycle 2 rotations per qubit. If None, defaults to 1.0 for all.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Initialize scaling factors for cycle 1
        if k_vals_cycle1 is None or len(k_vals_cycle1) != n_qubits:
            self.k_vals_cycle1: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle1 = k_vals_cycle1
        
        # Initialize scaling factors for cycle 2
        if k_vals_cycle2 is None or len(k_vals_cycle2) != n_qubits:
            self.k_vals_cycle2: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle2 = k_vals_cycle2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map encoding the input x.

        The encoding follows two consecutive cycles with ring entanglement layers and a final global complete-graph entanglement layer.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80

        # ----- Cycle 1: Individual Qubit Rotations (Order: Rz, Rx, Ry) -----
        for qubit in range(self.n_qubits):
            p: int = 0
            # Process features assigned to this qubit
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                angle: float = self.k_vals_cycle1[qubit] * np.pi * x[idx]
                position: int = p + 1  # 1-indexed
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:  
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 1 (Nearest-Neighbor in a closed ring)
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Cycle 2: Individual Qubit Rotations (Order: Rx, Rz, Ry) -----
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                angle = self.k_vals_cycle2[qubit] * np.pi * x[idx]
                position = p + 1  # 1-indexed
                if position % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 2 (Nearest-Neighbor in a closed ring)
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Global Complete-Graph Entanglement Layer -----
        # Apply CNOT between every pair of distinct qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CNOT(wires=[i, j])
