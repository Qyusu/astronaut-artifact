import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedAdaptiveOverlapFeatureMap(BaseFeatureMap):
    """Optimized Adaptive Overlap Feature Map.

    This feature map segments an 80-dimensional (PCA-reduced) input into 4 overlapping blocks with an 8-feature overlap.
    The blocks are defined as follows:
      • Block 1: indices 0 to 23
      • Block 2: indices 16 to 39
      • Block 3: indices 32 to 55
      • Block 4: indices 48 to 79

    Within each block (with start index s_b and length L_b), the block is split into two halves:
      – The forward segment: indices from s_b to s_b + ⌊L_b/2⌋ - 1
      – The reverse segment: indices from s_b + ⌊L_b/2⌋ to s_b + L_b - 1, applied in reverse order.
    Each feature i is encoded via a rotation gate with angle θ_i = 1.05·π·x_i and rotation axis chosen
    cyclically based on i mod 3 (using qml.RZ if i mod 3 == 0, qml.RX if i mod 3 == 1, and qml.RY if i mod 3 == 2),
    with qubit assignment q = i mod 10.

    A local entanglement layer (U_local) is inserted between the forward and reverse segments of each block.
    U_local is implemented as a ring of CNOT gates over all qubits.

    A global entanglement layer (U_global), also a ring of CNOT gates, is applied between blocks.

    The block unitary is defined as:
       U^(b)(x) = U_reverse^(b)(x) · U_local · U_forward^(b)(x)
    and the overall unitary is
       U(x) = U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x).

    The quantum kernel is defined as:
       K(x,x') = |⟨0| U†(x) U(x') |0⟩|².

    Attributes:
      n_qubits (int): Number of qubits. Default is 10.
      theta_scale (float): Scaling factor for rotation angles. Default is 1.05 * π.
      blocks (list of tuple): List of (start, end) indices for each block. Default is [(0, 23), (16, 39), (32, 55), (48, 79)].
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.05 * np.pi, blocks: list = None) -> None:
        """Initialize the Optimized Adaptive Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.05 * π.
            blocks (list, optional): List of tuples (start, end) defining the block boundaries (inclusive).
                                     Defaults to [(0, 23), (16, 39), (32, 55), (48, 79)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.theta_scale = theta_scale
        self.blocks = blocks if blocks is not None else [(0, 23), (16, 39), (32, 55), (48, 79)]
        self.expected_features = 80

    def _apply_rotation(self, i: int, x: np.ndarray) -> None:
        """Apply a rotation gate for feature index i.

        Args:
            i (int): Feature index.
            x (np.ndarray): Input feature vector.
        """
        qubit = i % self.n_qubits
        angle = self.theta_scale * x[i]
        # Select the rotation gate based on i mod 3
        if i % 3 == 0:
            qml.RZ(phi=angle, wires=[qubit])
        elif i % 3 == 1:
            qml.RX(phi=angle, wires=[qubit])
        else:
            qml.RY(phi=angle, wires=[qubit])

    def _apply_local_entanglement(self) -> None:
        """Apply the local entanglement layer as a ring of CNOT gates over all qubits."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_global_entanglement(self) -> None:
        """Apply the global entanglement layer as a ring of CNOT gates over all qubits."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Adaptive Overlap Feature Map.
        
        The input vector x must have 80 features. For each block defined by (s, e) in self.blocks:
          1. Let L = e - s + 1 be the length of the block and H = ⌊L/2⌋.
          2. Forward segment: Apply rotation gates for indices i = s to s + H - 1 in sequential order.
          3. Insert local entanglement (U_local).
          4. Reverse segment: Apply rotation gates for indices j from s + L - 1 down to s + H in that order.
          5. After each block except the last (in the overall ordering), apply a global entanglement layer (U_global).
        
        The overall unitary is constructed in the order:
          U(x) = U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x),
        where the blocks are applied in reverse order.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input data must have {self.expected_features} features, but got {x.shape[0]}")
        
        # Process blocks in reverse order to match the overall unitary: U^(4), U^(3), U^(2), U^(1)
        block_list = list(reversed(self.blocks))
        num_blocks = len(block_list)
        
        for idx, (s, e) in enumerate(block_list):
            L = e - s + 1
            H = L // 2  # Floor division
            
            # Forward segment: indices from s to s + H - 1
            for i in range(s, s + H):
                self._apply_rotation(i, x)
            
            # Insert local entanglement between forward and reverse segments
            self._apply_local_entanglement()
            
            # Reverse segment: indices from s + L - 1 down to s + H (in descending order)
            for j in range(s + L - 1, s + H - 1, -1):
                self._apply_rotation(j, x)
            
            # After each block except the last, apply global entanglement
            if idx < num_blocks - 1:
                self._apply_global_entanglement()
