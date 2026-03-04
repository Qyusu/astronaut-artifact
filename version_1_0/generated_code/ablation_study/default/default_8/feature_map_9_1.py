import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveOverlapMultiStageEntanglementFeatureMap(BaseFeatureMap):
    """Adaptive Overlap Multi-Stage Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into 4 overlapping blocks with an intentional overlap of 6 features.
    The blocks are defined as follows:
        Block 1: indices 0 to 23
        Block 2: indices 18 to 41
        Block 3: indices 36 to 59
        Block 4: indices 54 to 79

    Within each block, a palindromic encoding is applied. Each block is split into a forward half and a reverse half.
    Each half is further divided into two sub-segments, with a local entanglement layer (a ring of CNOT gates) inserted
    between the sub-segments. All features are encoded by applying a rotation gate on the assigned qubit with angle
    θ = 1.05 · π · x (where x is normalized) and rotation axis chosen cyclically based on i mod 3 (RZ if i mod 3 = 0,
    RX if i mod 3 = 1, and RY if i mod 3 = 2), with qubit assignment q = i mod 10.

    Between blocks, a global entanglement layer (a uniform CNOT ring) is applied.

    The overall unitary is constructed as follows:
        Let U^(b)(x) denote the unitary (for block b) constructed by first encoding the forward half (with an internal
        local entanglement between its sub-segments) and then encoding the reverse half (also with an internal local
        entanglement). The overall unitary is then
            U(x) = U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x).

    The quantum kernel is given by:
        K(x,x') = |⟨0|U†(x)U(x')|0⟩|².

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        theta_scale (float): Scaling factor for rotation angles. Default is 1.05 * π.
        blocks (list): List of tuples defining the blocks as (start_index, end_index) (inclusive).
                       Default is [(0, 23), (18, 41), (36, 59), (54, 79)].
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.05 * np.pi,
                 blocks: list = None) -> None:
        """Initialize the Adaptive Overlap Multi-Stage Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            theta_scale (float, optional): Scaling factor for rotation angles (θ = theta_scale * x_i). Default is 1.05 * π.
            blocks (list, optional): List of tuples specifying the start and end indices (inclusive) of each block.
                                     Defaults to [(0, 23), (18, 41), (36, 59), (54, 79)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.theta_scale = theta_scale
        self.blocks = blocks if blocks is not None else [(0, 23), (18, 41), (36, 59), (54, 79)]
        self.expected_features = 80

    def _apply_rotations(self, indices, x):
        """Apply rotation gates for a list of feature indices.

        Args:
            indices (list): List of feature indices to process.
            x (np.ndarray): Input feature vector.
        """
        for i in indices:
            qubit = i % self.n_qubits
            angle = self.theta_scale * x[i]
            # Choose rotation axis based on i mod 3
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

    def _apply_local_entanglement(self):
        """Apply a local entanglement layer (ring of CNOT gates over all qubits)."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Overlap Multi-Stage Entanglement Feature Map.
        
        The input vector x is expected to have 80 features. Blocks are processed in reverse order to form the overall unitary
        U(x) = U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x), where U_global is a global
        entanglement layer (a ring of CNOT gates).
        
        Within each block defined by (s, e):
          - Let L = e - s + 1 be the block length.
          - Set H = L // 2 as the number of features in the forward half.
          - Divide the forward half into two sub-segments: 
                forward_seg1: indices s to s + m_f - 1, where m_f = H // 2,
                forward_seg2: indices s + m_f to s + H - 1.
          - Apply these rotations in order, with a local entanglement layer inserted between the segments.
          - For the reverse half (indices s+H to e), compute the mirrored indices as:
                R = [s + L - 1 - j for j in range(L - H)],
            then divide R into two sub-segments (with m_r = len(R) // 2) and apply rotations with a local entanglement layer
            between them.
        
        After each block (except the last), a global entanglement layer is applied.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input data must have {self.expected_features} features, but got {x.shape[0]}")

        # Global entanglement: a ring of CNOT gates
        def apply_global_entanglement():
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

        # Process blocks in reverse order to form the overall unitary as specified
        block_list = list(reversed(self.blocks))
        num_blocks = len(block_list)

        for idx, (s, e) in enumerate(block_list):
            L = e - s + 1  # Block length
            H = L // 2     # Forward half length
            
            # --- Forward Half ---
            # Subdivide forward half into two segments
            m_f = H // 2
            forward_seg1 = list(range(s, s + m_f))
            forward_seg2 = list(range(s + m_f, s + H))
            
            # Apply forward sub-segment 1
            self._apply_rotations(forward_seg1, x)
            # Insert local entanglement for forward half
            self._apply_local_entanglement()
            # Apply forward sub-segment 2
            self._apply_rotations(forward_seg2, x)
            
            # --- Reverse Half ---
            # Reverse half indices: from s+H to e
            rev_n = L - H
            # Compute mirrored indices: R = [s + L - 1 - j for j in range(rev_n)], which is in increasing order
            R = [s + L - 1 - j for j in range(rev_n)]
            m_r = len(R) // 2
            reverse_seg1 = R[:m_r]
            reverse_seg2 = R[m_r:]
            
            # Apply reverse sub-segment 1
            self._apply_rotations(reverse_seg1, x)
            # Insert local entanglement for reverse half
            self._apply_local_entanglement()
            # Apply reverse sub-segment 2
            self._apply_rotations(reverse_seg2, x)
            
            # Global entanglement between blocks, except after the last block
            if idx < num_blocks - 1:
                apply_global_entanglement()
