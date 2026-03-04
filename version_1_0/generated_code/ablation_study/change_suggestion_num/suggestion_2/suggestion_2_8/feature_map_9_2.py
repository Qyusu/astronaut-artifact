import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class DoubleCycleAdaptiveOffsetLayeredBipartiteGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Double Cycle with Adaptive Offset and Layered Bipartite Global Entanglement Feature Map
    
    This feature map encodes an 80-dimensional input by cyclically distributing features to Q qubits
    using a modulo-based assignment. It applies two cycles of single-qubit rotations with a nearest-neighbor
    ring entanglement after each cycle, followed by a layered bipartite global entanglement.
    
    Cycle 1:
      - Each qubit q applies rotations in the order: Rz, Rx, Ry. The rotation angle is computed as:
          angle = k_vals_cycle1[q] * π * x_{q,p}
        where p is the position of the feature (starting at 1) assigned to the qubit.
      - A closed ring entanglement is applied by executing CNOT gates between nearest neighbors in a ring.
    
    Cycle 2:
      - Each qubit applies rotations in the order: Rx, Rz, Ry with angles:
          angle = (k_vals_cycle2[q] + g_vals[q]) * π * x_{q,p}
      - A second ring entanglement (CNOT gates in a closed ring) follows the single-qubit rotations.
    
    Layered Bipartite Global Entanglement:
      - Layer 1: Pairs of adjacent qubits are entangled via CNOT gates (e.g., (0,1), (2,3), etc.).
      - Layer 2: The first qubit from each pair is connected in a balanced (bipartite) tree structure using CNOT gates.
    
    The overall operation is given by:
      U(x) = U_bp · U_ring^(2) ( ⨂[q=1 to Q] U_q^(2)(x) ) · U_ring^(1) ( ⨂[q=1 to Q] U_q^(1)(x) )
    resulting in the kernel:
      K(x, x') = |⟨0| U†(x) U(x') |0⟩|²
    
    Note: All scaling factors (k_vals) and offsets (g_vals) are determined via fixed (non-trainable) statistical analysis.
    """

    def __init__(self, 
                 n_qubits: int, 
                 k_vals_cycle1: Optional[List[float]] = None, 
                 k_vals_cycle2: Optional[List[float]] = None, 
                 g_vals: Optional[List[float]] = None) -> None:
        """Initialize the feature map with per-qubit scaling factors and adaptive offsets.
        
        Args:
            n_qubits (int): Number of qubits.
            k_vals_cycle1 (Optional[List[float]]): Scaling factors for Cycle 1 rotations; defaults to 1.0 for each qubit.
            k_vals_cycle2 (Optional[List[float]]): Scaling factors for Cycle 2 rotations; defaults to 1.0 for each qubit.
            g_vals (Optional[List[float]]): Adaptive global offset values for Cycle 2; defaults to 0.0 for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set default scaling factors for Cycle 1 if not provided
        if k_vals_cycle1 is None or len(k_vals_cycle1) != n_qubits:
            self.k_vals_cycle1: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle1 = k_vals_cycle1

        # Set default scaling factors for Cycle 2 if not provided
        if k_vals_cycle2 is None or len(k_vals_cycle2) != n_qubits:
            self.k_vals_cycle2: List[float] = [1.0] * n_qubits
        else:
            self.k_vals_cycle2 = k_vals_cycle2

        # Set default adaptive offsets if not provided
        if g_vals is None or len(g_vals) != n_qubits:
            self.g_vals: List[float] = [0.0] * n_qubits
        else:
            self.g_vals = g_vals

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit feature map for the input sample x.
        
        The method encodes the input through two cycles of rotations and ring entanglement,
        followed by a layered bipartite global entanglement stage.
        
        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        n_features: int = x.shape[0]  # Expecting 80 features
        
        # ----- Cycle 1: Per-Qubit Rotations (Order: Rz, Rx, Ry) -----
        for qubit in range(self.n_qubits):
            p: int = 0
            # Assign features to the qubit using cyclic modulo-indexing
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                position: int = p + 1  # 1-indexed position
                angle: float = self.k_vals_cycle1[qubit] * np.pi * x[idx]
                if position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring Entanglement Layer for Cycle 1: Nearest-neighbor CNOTs in a closed ring
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ----- Cycle 2: Per-Qubit Rotations (Order: Rx, Rz, Ry) -----
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                position = p + 1
                # Incorporate adaptive offset in the rotation angle
                angle = (self.k_vals_cycle2[qubit] + self.g_vals[qubit]) * np.pi * x[idx]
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
        
        # ----- Layered Bipartite Global Entanglement -----
        
        # Layer 1: Pair adjacent qubits (e.g., (0,1), (2,3), ...)
        for q in range(0, self.n_qubits, 2):
            if (q + 1) < self.n_qubits:
                qml.CNOT(wires=[q, q + 1])
        
        # Layer 2: Connect the first qubit of each pair in a balanced tree structure
        # Collect representative qubits (first qubit from each pair)
        reps = [q for q in range(0, self.n_qubits, 2)]
        # Connect the representatives pairwise
        for i in range(0, len(reps) - 1, 2):
            qml.CNOT(wires=[reps[i], reps[i + 1]])
        
        # (Optional further layers could be added recursively for a deeper tree structure if needed.)
