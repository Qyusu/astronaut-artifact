import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Optional


class PermutationEnhancedTripleCycleHybridFeatureMapWithLinearPhaseShift(BaseFeatureMap):
    """
    Permutation Enhanced Triple Cycle Hybrid Feature Map with Linear Phase Shift

    This feature map encodes an 80-dimensional input by distributing the features among Q qubits via a
    modulo-based cyclic assignment. It performs three encoding cycles with distinct rotation orders and
    rotation angle modifications, and incorporates a fixed permutation in the second cycle to enhance
    correlation extraction by reordering the feature-to-qubit mapping.

    Cycle 1:
      - Each qubit q encodes its assigned features using a fixed rotation order: [Rz, Rx, Ry].
      - The rotation angle for a feature at local position p (1-indexed) is computed as:
            angle = k_vals_cycle1[q] * π * x
      - A ring entanglement layer (nearest-neighbor CNOTs in a closed ring) is applied after the rotations.

    Cycle 2:
      - A predetermined, fixed permutation P is applied on the feature indices to obtain a reordering.
      - The rotation order is [Rx, Rz, Ry].
      - The rotation angle is modified to include a fixed linear phase shift: 
            angle = (k_vals_cycle2[q] + α * p) * π * x_{P(index)}
        where p is the feature's local index (1-indexed) and α is a preset constant.
      - A corresponding ring entanglement layer follows.

    Cycle 3:
      - The encoding reverts to the original feature ordering with rotation order [Rz, Ry, Rx].
      - The rotation angle is computed as:
            angle = k_vals_cycle3[q] * π * x
      - A third ring entanglement layer is applied.

    Global Entanglement:
      - Layered bipartite entanglement is applied post the cycles:
          * Layer 1: Pair adjacent qubits via CNOT (e.g., (0,1), (2,3), ...).
          * Layer 2: Connect the representative qubits (first qubit from each pair) in a balanced tree structure
            by applying CNOT gates pairwise.

    Overall, the unitary operator U(x) is given by:
      U(x) = U_tree · U_ring^(3) (⊗[q] U_q^(3)(x)) · U_ring^(2) (⊗[q] U_q^(2)(x)) · U_ring^(1) (⊗[q] U_q^(1)(x))
    and the kernel is K(x,x') = |⟨0| U†(x) U(x') |0⟩|².

    All scaling factors and the linear phase shift parameter are fixed and determined offline from classical
    statistical analysis.
    """

    def __init__(self,
                 n_qubits: int,
                 k_vals_cycle1: Optional[List[float]] = None,
                 k_vals_cycle2: Optional[List[float]] = None,
                 k_vals_cycle3: Optional[List[float]] = None,
                 alpha: float = 0.1,
                 permutation: Optional[np.ndarray] = None) -> None:
        """Initialize the feature map with per-qubit scaling factors, linear phase shift and permutation.
        
        Args:
            n_qubits (int): Number of qubits.
            k_vals_cycle1 (Optional[List[float]]): Scaling factors for Cycle 1 rotations; default is 1.0 for each qubit.
            k_vals_cycle2 (Optional[List[float]]): Scaling factors for Cycle 2 rotations; default is 1.0 for each qubit.
            k_vals_cycle3 (Optional[List[float]]): Scaling factors for Cycle 3 rotations; default is 1.0 for each qubit.
            alpha (float): Fixed constant for the linear phase shift in Cycle 2.
            permutation (Optional[np.ndarray]): A fixed permutation array of length 80 for Cycle 2. Defaults to identity.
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

        self.alpha: float = alpha

        # Set the fixed permutation for Cycle 2. Expect a permutation of indices [0, 1, ..., 79].
        if permutation is None or permutation.shape[0] != 80:
            self.permutation: np.ndarray = np.arange(80)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit feature map for an 80-dimensional input sample x.
        
        The input is split and cyclically assigned to the qubits. Three cycles of rotations (with different
        rotation orders and angle formulas) are applied, each followed by a ring entanglement.
        In Cycle 2, a fixed permutation reorders the feature indices and a linear phase shift is added.
        Finally, a layered bipartite tree entanglement structure is employed to capture global correlations.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        n_features: int = x.shape[0]  # Expected to be 80
        
        # ------------- Cycle 1: Rotation Order [Rz, Rx, Ry] -------------
        for qubit in range(self.n_qubits):
            p: int = 0  # local feature counter for the qubit
            while (qubit + p * self.n_qubits) < n_features:
                idx: int = qubit + p * self.n_qubits
                local_position: int = p + 1  # converting to 1-indexed
                angle: float = self.k_vals_cycle1[qubit] * np.pi * x[idx]
                # Apply rotations based on local position modulo 3
                if local_position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif local_position % 3 == 2:
                    qml.RX(phi=angle, wires=[qubit])
                else:  
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring entanglement for Cycle 1: nearest-neighbor CNOTs in a closed ring
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ------------- Cycle 2: Apply Permutation then Rotation Order [RX, RZ, RY] -------------
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                original_idx: int = qubit + p * self.n_qubits
                # Apply the fixed permutation P to the feature index
                permuted_idx: int = int(self.permutation[original_idx])
                local_position: int = p + 1
                # Compute rotation angle with a linear phase shift term
                angle = (self.k_vals_cycle2[qubit] + self.alpha * local_position) * np.pi * x[permuted_idx]
                if local_position % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif local_position % 3 == 2:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
                p += 1
        
        # Ring entanglement for Cycle 2
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ------------- Cycle 3: Rotation Order [Rz, Ry, RX] -------------
        for qubit in range(self.n_qubits):
            p = 0
            while (qubit + p * self.n_qubits) < n_features:
                idx = qubit + p * self.n_qubits
                local_position = p + 1
                angle = self.k_vals_cycle3[qubit] * np.pi * x[idx]
                if local_position % 3 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                elif local_position % 3 == 2:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])
                p += 1
        
        # Ring entanglement for Cycle 3
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # ------------- Global Entanglement: Layered Bipartite Tree Structure -------------
        # Layer 1: Pair adjacent qubits via CNOT gates (e.g., qubits 0-1, 2-3, ...)
        for q in range(0, self.n_qubits, 2):
            if (q + 1) < self.n_qubits:
                qml.CNOT(wires=[q, q + 1])
        
        # Layer 2: Connect representative qubits (first qubit from each pair) in a balanced tree
        representatives = [q for q in range(0, self.n_qubits, 2)]
        for i in range(0, len(representatives) - 1, 2):
            qml.CNOT(wires=[representatives[i], representatives[i + 1]])
        
        # End of feature map circuit
