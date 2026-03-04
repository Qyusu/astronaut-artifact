import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class TripleCycleGlobalOffsetLayeredBipartiteTreeEntanglementFeatureMap(BaseFeatureMap):
    """
    Triple Cycle with Global Offset and Layered Bipartite Tree Entanglement Feature Map
    
    This feature map implements a three-cycle encoding where an 80-dimensional input vector is
    cyclically distributed among Q qubits using a modulo-based assignment. 
    
    Cycle 3:
      - Each qubit encodes its features with the rotation sequence [Rz, Ry, Rx].
      - The rotation angles are computed as (k_q^(3) + g_q) * π * x, where k_q^(3) is a per-qubit scaling factor
        and g_q is a non-trainable global offset derived from overall feature statistics.
      - No entanglement is applied after this cycle.
    
    Cycle 1:
      - Features are encoded using the rotation order [Rz, Rx, Ry] with scaling factors k_q^(1).
      - This is followed by a ring entanglement layer which applies nearest-neighbor CNOT gates in a closed ring.
    
    Cycle 2:
      - Features are encoded using the order [RX, RZ, RY] with scaling factors k_q^(2).
      - Followed by a second ring entanglement layer.
    
    Finally, a layered bipartite tree entanglement is applied to capture multi-scale global correlations.
    This is implemented in two steps:
      1. Layer 1: Pair adjacent qubits (e.g., (0,1), (2,3), etc.) using CNOT gates.
      2. Layer 2: Connect selected representative qubits (the first qubit from each pair) in a balanced pairing.
    
    The overall unitary is given by:
      U(x) = U_tree · U_ring^(2)( ⨂ U_q^(2)(x) ) · U_ring^(1)( ⨂ U_q^(1)(x) ) · ( ⨂ U_q^(3)(x) )
    such that the kernel is K(x,x') = |⟨0| U†(x) U(x') |0⟩|².
    
    Note: The scaling factors k_vals_cycle1, k_vals_cycle2, k_vals_cycle3 and the offset values g_vals
    are assumed to be computed offline.
    """

    def __init__(self,
                 n_qubits: int,
                 k_vals_cycle1: Optional[List[float]] = None,
                 k_vals_cycle2: Optional[List[float]] = None,
                 k_vals_cycle3: Optional[List[float]] = None,
                 g_vals: Optional[List[float]] = None) -> None:
        """Initialize the triple-cycle feature map with per-qubit scaling factors and global offsets.
        
        Args:
            n_qubits (int): Number of qubits.
            k_vals_cycle1 (Optional[List[float]]): Scaling factors for Cycle 1. Defaults to 1.0 per qubit if not provided.
            k_vals_cycle2 (Optional[List[float]]): Scaling factors for Cycle 2. Defaults to 1.0 per qubit if not provided.
            k_vals_cycle3 (Optional[List[float]]): Scaling factors for Cycle 3. Defaults to 1.0 per qubit if not provided.
            g_vals (Optional[List[float]]): Global offset values for Cycle 3. Defaults to 0.0 per qubit if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set default scaling factors if not provided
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

        if g_vals is None or len(g_vals) != n_qubits:
            self.g_vals: List[float] = [0.0] * n_qubits
        else:
            self.g_vals = g_vals

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for encoding the input sample x using a triple cycle approach
        and layered bipartite tree entanglement.
        
        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80
        
        # ----- Cycle 3: Per-Qubit Rotations (Order: Rz, Ry, Rx) with Global Offset -----
        # These rotations incorporate global information without an immediate entanglement layer.
        for qubit in range(self.n_qubits):
            p: int = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                position: int = p + 1  # 1-indexed position
                angle: float = (self.k_vals_cycle3[qubit] + self.g_vals[qubit]) * np.pi * x[idx]
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])
                p += 1
        
        # ----- Cycle 1: Per-Qubit Rotations (Order: Rz, Rx, Ry) -----
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                position = p + 1
                angle = self.k_vals_cycle1[qubit] * np.pi * x[idx]
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 1: Nearest-neighbor CNOTs in a closed ring
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Cycle 2: Per-Qubit Rotations (Order: RX, RZ, RY) -----
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                position = p + 1
                angle = self.k_vals_cycle2[qubit] * np.pi * x[idx]
                if position % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 2: Nearest-neighbor CNOTs in a closed ring
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Layered Bipartite Tree Entanglement -----
        # Layer 1: Pair adjacent qubits (e.g., (0,1), (2,3), ...)
        for q in range(0, self.n_qubits, 2):
            if (q + 1) < self.n_qubits:
                qml.CNOT(wires=[q, q + 1])
        
        # Layer 2: Connect representative qubits (first qubit from each pair) in a balanced manner
        reps = [q for q in range(0, self.n_qubits, 2)]
        # Pair adjacent representatives
        for i in range(0, len(reps) - 1, 2):
            qml.CNOT(wires=[reps[i], reps[i + 1]])
