import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class DoubleCycleSelectiveBipartiteGlobalOffsetEnhancementFeatureMap(BaseFeatureMap):
    """
    Double Cycle with Selective Bipartite and Global Offset Enhancement Feature Map
    
    This feature map partitions an 80-dimensional input among Q qubits using a modulo-based cyclic assignment.
    The encoding is performed in two cycles:

    Cycle 1:
      - Each qubit encodes its allocated features with a rotation gate sequence in the order [Rz, Rx, Ry].
      - The rotation angle is computed as: k_vals_cycle1[q] * π * x, where k_vals_cycle1 are fixed per-qubit scaling factors
        derived from local feature variance.
      - A ring entanglement layer is applied where a CNOT gate connects each qubit to its neighbor in a closed ring.

    Cycle 2:
      - Each qubit encodes its features with a rotation sequence in the order [Rx, Rz, Ry].
      - The rotation angle is computed as: (k_vals_cycle2[q] + k_global) * π * x, thus incorporating an extra global offset.
      - A second ring entanglement layer is applied following these rotations.

    Finally, a selective bipartite entanglement layer is applied where qubits are paired (e.g., (0,1), (2,3), etc.) using CNOT gates.
    This design balances local correlations (through the ring layers) with key global correlations captured by the selective bipartite entanglement.
    
    Overall, the circuit implements:
      U(x) = U_bp · U_ring^(2) ( ⨂ U^(2)(x) ) · U_ring^(1) ( ⨂ U^(1)(x) ),
    and the quantum kernel is defined as:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    
    Note: The scaling factors k_vals_cycle1, k_vals_cycle2, and the global offset k_global should be computed offline
    based on feature variances to guarantee stable rotation angles.
    """

    def __init__(self,
                 n_qubits: int,
                 k_vals_cycle1: Optional[List[float]] = None,
                 k_vals_cycle2: Optional[List[float]] = None,
                 k_global: float = 0.0) -> None:
        """Initialize the feature map with per-qubit scaling factors and a global offset.
        
        Args:
            n_qubits (int): Number of qubits.
            k_vals_cycle1 (Optional[List[float]]): Scaling factors for cycle 1. Defaults to 1.0 for each qubit if not provided.
            k_vals_cycle2 (Optional[List[float]]): Scaling factors for cycle 2. Defaults to 1.0 for each qubit if not provided.
            k_global (float): Global offset added in cycle 2. Defaults to 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        if k_vals_cycle1 is None or len(k_vals_cycle1) != n_qubits:
            self.k_vals_cycle1: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle1 = k_vals_cycle1
        
        if k_vals_cycle2 is None or len(k_vals_cycle2) != n_qubits:
            self.k_vals_cycle2: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle2 = k_vals_cycle2
        
        self.k_global: float = k_global
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for encoding the input sample x using two rotation cycles and entanglement layers.
        
        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80
        
        # ----- Cycle 1: Per-Qubit Rotations (Order: Rz, Rx, Ry) -----
        for qubit in range(self.n_qubits):
            p: int = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                angle: float = self.k_vals_cycle1[qubit] * np.pi * x[idx]
                position: int = p + 1  # 1-indexed feature position
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 1: Connect each qubit with its neighbor in a closed ring
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Cycle 2: Per-Qubit Rotations (Order: RX, RZ, RY) with Global Offset -----
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                angle = (self.k_vals_cycle2[qubit] + self.k_global) * np.pi * x[idx]
                position = p + 1
                if position % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 2: Connect each qubit with its neighbor in a closed ring
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Selective Bipartite Entanglement -----
        # Pair qubits as (0,1), (2,3), etc. to capture global correlations
        for q in range(0, self.n_qubits, 2):
            if (q + 1) < self.n_qubits:
                qml.CNOT(wires=[q, q + 1])
