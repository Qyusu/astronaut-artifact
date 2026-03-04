import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StaggeredSubBlockEntanglementOverlappingFeatureMapWith115Scaling(BaseFeatureMap):
    """Staggered Sub-Block Entanglement Overlapping Feature Map with 1.15 Scaling.
    
    This quantum feature map segments an 80-dimensional input vector into 5 overlapping blocks with the following
    index ranges:
      - Block 1: indices 0–19
      - Block 2: indices 15–34
      - Block 3: indices 30–49
      - Block 4: indices 45–64
      - Block 5: indices 60–79
    Each block contains 20 features. Within a block, a palindromic encoding is applied by splitting the block into two
    halves (first 10 features and last 10 features). Each half is subdivided into two sub-blocks of 5 features each.
    For the forward half, the first sub-block (indices s to s+4) is processed by applying rotation gates sequentially,
    then a local entanglement layer (implemented as a ring of CNOT gates across the 10 qubits) is inserted, and
    subsequently the second sub-block (indices s+5 to s+9) is processed. The reverse half is processed in mirrored order
    (i.e. the indices from s+10 to s+19 are reversed and similarly subdivided), enforcing a palindromic symmetry.
    In all cases, each feature i is encoded using a rotation gate with angle θ = 1.15·π·x_i (with x_i normalized),
    the rotation axis being chosen cyclically based on i mod 3 (R_z if i mod 3 = 0, R_x if i mod 3 = 1, R_y if i mod 3 = 2),
    and the qubit assignment is q = i mod 10.
    Between consecutive blocks, a unified global entanglement layer (a ring of CNOT gates) is applied.

    Overall, the unitary is constructed (in operator multiplication order) as:
      U(x) = U^(5)(x) · U_global · U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x),
    where U^(b)(x) = U_reverse^(b)(x) · U_local^(b)(x) · U_forward^(b)(x) is the block unitary for block b.

    The quantum kernel is defined by:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|².

    Attributes:
      n_qubits (int): Number of qubits. Default is 10.
      theta_scale (float): Scaling factor for rotation angles. Default is 1.15 · π.
      blocks (list of tuple): List of tuples defining the start and end indices (inclusive) for each block.
                                Default is [(0, 19), (15, 34), (30, 49), (45, 64), (60, 79)].
    """
    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.15 * np.pi, blocks: list = None) -> None:
        """Initialize the Staggered Sub-Block Entanglement Overlapping Feature Map with 1.15 Scaling.
        
        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.15 · π.
            blocks (list of tuple, optional): List of (start, end) indices defining each block. Defaults to
                                               [(0, 19), (15, 34), (30, 49), (45, 64), (60, 79)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.theta_scale = theta_scale
        self.blocks = blocks if blocks is not None else [(0, 19), (15, 34), (30, 49), (45, 64), (60, 79)]
        self.expected_features = 80

    def _apply_rotations(self, indices: list, x: np.ndarray) -> None:
        """Apply rotation gates for the given feature indices.
        
        Args:
            indices (list): List of feature indices to process.
            x (np.ndarray): Input feature vector.
        """
        for i in indices:
            qubit = i % self.n_qubits
            angle = self.theta_scale * x[i]
            if i % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif i % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RY(phi=angle, wires=[qubit])

    def _local_entanglement(self) -> None:
        """Apply a local entanglement layer as a ring of CNOT gates over all qubits."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _global_entanglement(self) -> None:
        """Apply a global entanglement layer (ring of CNOT gates) over all qubits."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Adaptive Overlap Multi-Stage Entanglement Feature Map.
        
        The input vector x is expected to have 80 features. The circuit is constructed by processing 5 overlapping blocks
        in reverse order (so that the overall unitary is U^(5) · U_global · U^(4) · U_global · U^(3) · U_global · U^(2) · U_global · U^(1)).
        Within each block, the 20 features are split into a forward half (first 10 features) and a reverse half (last 10 features),
        each further subdivided into two sub-blocks of 5 features. A local entanglement layer (a short ring of CNOT gates) is
        inserted between the sub-blocks of each half.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input data must have {self.expected_features} features, but got {x.shape[0]}")

        # Process blocks in reverse order to form the overall unitary
        block_list = list(reversed(self.blocks))
        num_blocks = len(block_list)

        for idx, (s, e) in enumerate(block_list):
            # Each block is assumed to have 20 features
            if (e - s + 1) != 20:
                raise ValueError(f"Each block must contain 20 features; block with indices ({s}, {e}) has {e - s + 1} features.")

            # Forward half: indices s to s+9
            forward_indices = list(range(s, s + 10))
            # Split forward half into two sub-blocks of 5 features each
            forward_subblock1 = forward_indices[:5]
            forward_subblock2 = forward_indices[5:]
            
            # Apply forward encoding
            self._apply_rotations(forward_subblock1, x)
            self._local_entanglement()
            self._apply_rotations(forward_subblock2, x)
            
            # Reverse half: indices s+10 to s+19, but processed in reversed order for palindromic encoding
            reverse_indices = list(range(s + 10, s + 20))[::-1]
            # Split reverse half into two sub-blocks of 5 features each
            reverse_subblock1 = reverse_indices[:5]
            reverse_subblock2 = reverse_indices[5:]
            
            # Apply reverse encoding
            self._apply_rotations(reverse_subblock1, x)
            self._local_entanglement()
            self._apply_rotations(reverse_subblock2, x)
            
            # After each block (except the last in the reversed order), apply global entanglement
            if idx < num_blocks - 1:
                self._global_entanglement()
