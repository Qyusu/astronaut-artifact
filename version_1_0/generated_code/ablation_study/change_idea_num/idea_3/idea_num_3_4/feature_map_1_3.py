import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockEncodedGlobalEntanglementMap(BaseFeatureMap):
    """Block Encoded Global Entanglement Map feature map.

    This feature map divides the 80-dimensional input into 8 blocks (each block containing 10 features).
    For each block b (b = 0, …, 7), every qubit i (i = 0, …, n_qubits - 1) undergoes an RX rotation
    with an angle θ(b, i) = 2π · x[10*b + i] (using 0-indexing).
    After each block's rotations, a global entanglement operator is applied. Here, the global entanglement is
    implemented as an all-to-all CZ gate configuration, where CZ gates are applied between every pair of distinct qubits.

    The overall mapping is:
        |Φ(x)⟩ = ∏_(b=0)^7 [ U_global ( ⊗_(i=0)^(n_qubits-1) RX(2π · x[10*b + i]) ) ] |0⟩^(⊗ n_qubits),
    where U_global implements the all-to-all CZ entanglement.

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
                       The input feature vector should have a length of 80 when n_qubits is 10.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the Block Encoded Global Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits to be used in the circuit (default: 10).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = 8  # The input (80 features) is divided into 8 blocks

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block Encoded Global Entanglement Map.

        The input x is expected to be a 1D numpy array of length (n_blocks * n_qubits) (80 for n_qubits=10), with each value
        normalized to the range [0, 1].

        For each block b, the circuit applies:
          - An RX rotation on each qubit with an angle 2π * x[10*b + i],
          - Followed by a global entanglement operator implemented as an all-to-all CZ gate configuration.

        Args:
            x (np.ndarray): Input feature vector of shape (n_blocks * n_qubits,).
        """
        expected_length: int = self.n_blocks * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")

        # Process each block
        for b in range(self.n_blocks):
            # Apply RX rotations for each qubit in the current block
            for i in range(self.n_qubits):
                # Calculate the rotation angle for qubit i in block b
                angle: float = 2 * np.pi * x[b * self.n_qubits + i]
                qml.RX(phi=angle, wires=[i])
            
            # Apply global entanglement using an all-to-all CZ gate configuration
            # Iterate over all unique pairs of qubits (i, j) with i < j
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
