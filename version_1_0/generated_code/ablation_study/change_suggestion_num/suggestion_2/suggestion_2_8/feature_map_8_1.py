import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class TripleCycleGlobalOffsetHybridStarRingEntanglementFeatureMap(BaseFeatureMap):
    """
    Triple Cycle with Global Offset and Hybrid Star-Ring Entanglement Feature Map
    
    This feature map partitions an 80-dimensional input across Q qubits using a modulo-based cyclic assignment.
    It applies three consecutive cycles of single-qubit rotations with different rotation orders and scaling factors:

    Cycle 1:
      - Rotation order: [Rz, Rx, Ry]
      - Angle: k_vals_cycle1[q] * π * x_{q,p}
      - Followed by a ring entanglement layer: for each qubit, apply CNOT between qubit q and (q+1) mod Q.

    Cycle 2:
      - Rotation order: [Rx, Rz, Ry]
      - Angle: k_vals_cycle2[q] * π * x_{q,p}
      - Followed by a second ring entanglement layer (same structure).

    Cycle 3:
      - Rotation order: [Rz, Ry, Rx]
      - Angle: (k_vals_cycle3[q] + k_global) * π * x_{q,p}
      - No immediate entanglement after the rotations.

    Finally, a hybrid entanglement layer is applied which consists of:
      - A star entanglement: using qubit 0 as the hub, apply CNOT from qubit 0 to all other qubits.
      - A supplementary ring entanglement layer connecting qubits in a closed ring.

    Feature Assignment:
      For an input x of length 80, feature index i (0-indexed) is assigned to qubit q = i mod Q and position p = (i // Q) + 1 (1-indexed).

    The overall unitary operator is:
      U(x) = U_hybrid ( ⨂ U^(3)(x) ) · U_ring^(2) ( ⨂ U^(2)(x) ) · U_ring^(1) ( ⨂ U^(1)(x) ),
    and the quantum kernel is given by K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    
    Note: The per-qubit scaling factors k_vals_cycle1, k_vals_cycle2, and k_vals_cycle3, as well as the global offset k_global,
    are computed offline from data variances and normalized to maintain stable rotation angles.
    """

    def __init__(self, 
                 n_qubits: int,
                 k_vals_cycle1: Optional[List[float]] = None,
                 k_vals_cycle2: Optional[List[float]] = None,
                 k_vals_cycle3: Optional[List[float]] = None,
                 k_global: float = 0.0) -> None:
        """
        Initialize the Triple Cycle Feature Map with per-qubit scaling factors for each cycle and a global offset.
        
        Args:
            n_qubits (int): Number of qubits (execution on a 10-qubit simulator is expected).
            k_vals_cycle1 (Optional[List[float]]): Scaling factors for cycle 1. Defaults to 1.0 for all qubits if not provided.
            k_vals_cycle2 (Optional[List[float]]): Scaling factors for cycle 2. Defaults to 1.0 for all qubits if not provided.
            k_vals_cycle3 (Optional[List[float]]): Scaling factors for cycle 3. Defaults to 1.0 for all qubits if not provided.
            k_global (float): Global offset added in cycle 3. Defaults to 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set default scaling factors if not provided or if length mismatches
        if k_vals_cycle1 is None or len(k_vals_cycle1) != n_qubits:
            self.k_vals_cycle1: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle1 = k_vals_cycle1
        
        if k_vals_cycle2 is None or len(k_vals_cycle2) != n_qubits:
            self.k_vals_cycle2: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle2 = k_vals_cycle2
        
        if k_vals_cycle3 is None or len(k_vals_cycle3) != n_qubits:
            self.k_vals_cycle3: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle3 = k_vals_cycle3
        
        self.k_global: float = k_global
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for encoding the input sample x using three cycles of rotations and a hybrid entanglement layer.

        The process is as follows:
          1. Cycle 1: Apply rotations in order [Rz, Rx, Ry] with angles k_vals_cycle1[q] * π * x, then apply a ring entanglement layer.
          2. Cycle 2: Apply rotations in order [RX, RZ, RY] with angles k_vals_cycle2[q] * π * x, then apply a second ring entanglement layer.
          3. Cycle 3: Apply rotations in order [Rz, Ry, RX] with angles (k_vals_cycle3[q] + k_global) * π * x.
          4. Hybrid Entanglement: First, a star entanglement using qubit 0 as hub (CNOT from 0 to every other qubit) and then an extra ring entanglement layer.
          
        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Should be 80
        
        # ----- Cycle 1: Per-Qubit Rotations (Order: Rz, Rx, Ry) -----
        for qubit in range(self.n_qubits):
            p: int = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                angle: float = self.k_vals_cycle1[qubit] * np.pi * x[idx]
                position: int = p + 1  # 1-indexed position
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:  
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 1: Connect each qubit to its neighbor in a closed ring
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Cycle 2: Per-Qubit Rotations (Order: RX, RZ, RY) -----
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                angle = self.k_vals_cycle2[qubit] * np.pi * x[idx]
                position = p + 1
                if position % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 2
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Cycle 3: Per-Qubit Rotations with Global Offset (Order: Rz, Ry, RX) -----
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                # Incorporate global offset in the scaling factor
                angle = (self.k_vals_cycle3[qubit] + self.k_global) * np.pi * x[idx]
                position = p + 1
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])
                p += 1
        
        # ----- Hybrid Entanglement Layer -----
        # Star Entanglement: Designate qubit 0 as the hub and entangle with all other qubits
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
        
        # Additional Ring Entanglement: Connect qubits in a closed ring to supplement star connectivity
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
