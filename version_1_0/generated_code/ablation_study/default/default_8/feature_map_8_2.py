import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class Overlapping5BlockHybridGlobalEntanglementFeatureMapWith115Scaling(BaseFeatureMap):
    """Overlapping 5-Block Hybrid Global Entanglement Feature Map with 1.15 Scaling.

    This feature map partitions an 80-dimensional input vector into 5 overlapping blocks such that:
      - Block 1 covers features 0 to 19,
      - Block 2 covers features 15 to 34,
      - Block 3 covers features 30 to 49,
      - Block 4 covers features 45 to 64, and
      - Block 5 covers features 60 to 79.

    Within each block (which contains 20 features), a palindromic encoding is performed:
      1. The forward encoding processes the first 10 features (from the block's starting index s to s+9) in sequential order.
         For each feature i, a rotation gate is applied on qubit (i mod n_qubits) with angle θ = 1.15·π·x[i] and
         a rotation axis chosen cyclically based on i mod 3 (using RZ if i mod 3 == 0, RX if i mod 3 == 1, and RY if i mod 3 == 2).
      2. Optionally, a local entanglement layer (a ring of CNOT gates over all qubits) can be applied immediately after the forward encoding.
      3. The reverse encoding then processes the remaining 10 features in reverse order to enforce a symmetric (palindromic) structure.
         This is done by mapping each index i in the reverse half to a mirrored index r = s + 19 - (i - (s + 10)).

    Between successive blocks, a unified global entanglement layer is inserted, implemented as a ring of CNOT gates
    connecting qubits 0 through n_qubits-1. This design reinforces correlations at block boundaries and helps
    maintain a shallow circuit depth suitable for NISQ hardware.

    The overall unitary is constructed as:
      U(x) = U^(5)(x) · U_global · U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x),
    where for each block b the unitary is defined as
      U^(b)(x) = U^(b)_reverse(x) · [optional U_local] · U^(b)_forward(x).

    The quantum kernel is given by:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|².

    Attributes:
      n_qubits (int): Number of qubits (default 10).
      theta_scale (float): Scaling factor for rotation angles (default 1.15 * π).
      blocks (list of tuple): List of tuples defining the start and end indices (inclusive) for each block.
                                Default is [(0, 19), (15, 34), (30, 49), (45, 64), (60, 79)].
      apply_local_entanglement (bool): If True, applies a local entanglement layer (a ring of CNOTs) within each block.
                                        Default is True.
    """

    def __init__(self, n_qubits: int = 10, theta_scale: float = 1.15 * np.pi, 
                 blocks: list = None, apply_local_entanglement: bool = True) -> None:
        """Initialize the Overlapping 5-Block Hybrid Global Entanglement Feature Map with 1.15 Scaling.

        Args:
            n_qubits (int, optional): Number of qubits to use. Default is 10.
            theta_scale (float, optional): Scaling factor for computing rotation angles (θ = theta_scale * x_i).
                                           Default is 1.15 * π.
            blocks (list, optional): List of tuples specifying the start and end indices (inclusive) for each block.
                                     Defaults to [(0, 19), (15, 34), (30, 49), (45, 64), (60, 79)].
            apply_local_entanglement (bool, optional): Whether to apply the local entanglement layer within each block.
                                                       Default is True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        self.blocks: list = blocks if blocks is not None else [(0, 19), (15, 34), (30, 49), (45, 64), (60, 79)]
        self.apply_local_entanglement: bool = apply_local_entanglement
        self.expected_features: int = 80  # The input should have 80 features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping 5-Block Hybrid Global Entanglement Feature Map with 1.15 Scaling.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.expected_features:
            raise ValueError(f"Input data must have {self.expected_features} features, but got {x.shape[0]}")
        
        # Define the cyclic sequence of rotation gate operations
        rotation_axes = [qml.RZ, qml.RX, qml.RY]
        
        # Process the blocks in reversed order to match the overall unitary structure:
        # U(x) = U^(5)(x) · U_global · U^(4)(x) · U_global · U^(3)(x) · U_global · U^(2)(x) · U_global · U^(1)(x)
        block_list = list(reversed(self.blocks))
        num_blocks = len(block_list)
        
        for idx, (start, end) in enumerate(block_list):
            # Each block is expected to have 20 features
            L = end - start + 1  # Should be 20
            if L != 20:
                raise ValueError(f"Each block must contain 20 features; got block with {L} features")
            
            # Forward encoding: process the first 10 features (from index start to start+9)
            for i in range(start, start + 10):
                qubit = i % self.n_qubits
                angle = self.theta_scale * x[i]
                axis_index = i % 3
                rotation_axes[axis_index](phi=angle, wires=[qubit])
            
            # Optional local entanglement layer within the block
            if self.apply_local_entanglement:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
            
            # Reverse encoding: process the last 10 features in reverse order
            # For j = 0,...,9, compute the mirrored index r = start + 19 - j
            for j in range(10):
                r = start + 19 - j
                qubit = r % self.n_qubits
                angle = self.theta_scale * x[r]
                axis_index = r % 3
                rotation_axes[axis_index](phi=angle, wires=[qubit])
            
            # Global entanglement layer between blocks (apply after each block except the last one in the reversed order)
            if idx < num_blocks - 1:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, target])
