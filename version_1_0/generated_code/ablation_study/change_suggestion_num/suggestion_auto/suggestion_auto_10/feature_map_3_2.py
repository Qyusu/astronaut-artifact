import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SeedFeatureMap(BaseFeatureMap):
    """
    Feature Pair Interaction Enhanced Map with Dynamic Permutations.

    This feature map encodes an 80-dimensional PCA-reduced MNIST sample into a quantum circuit using 10 qubits.
    The 80 features are partitioned into 8 blocks (layers) of 10 features each. In each layer l (0 <= l < 8), the
    qubit j (0 <= j < 10) is individually encoded using a fixed sequence of rotations: RX, RZ, and RY, with
    predetermined non-trainable coefficients (alpha, beta, gamma). An additional RX rotation is applied whose
    angle is computed as kappa times the difference between two features in the same block. The specific pair
    of features used in the extra rotation is cycled in a predetermined manner across layers to ensure all
    possible pairings are eventually considered.

    After encoding, the circuit applies an entanglement phase in two stages:
      1. Nearest-neighbor entanglement using controlled-Z (CZ) gates and a diagonal entanglement block pairing
         qubits separated by half the register size.
      2. In one designated layer, a fully connected entanglement block (applying CZ gates between all pairs
         of qubits) is executed to boost global connectivity.

    Between layers, a dynamic permutation operator is applied via a balanced cyclic scheme (using SWAP gates) to
    reorder the qubits and guarantee comprehensive inter-qubit interactions.

    The overall circuit prepared is given by:

        |Φ(x)⟩ = ∏[l=0 to 7] P^(l) · U_ent^(FC, if designated) · U_ent^(diag) · U_ent^(nn) · [⊗_{j=0}^{9} (RX(α·x[10l+j])
                 RZ(β·x[10l+j]) RY(γ·x[10l+j]) RX(κ · (x[10l+((j+l+1) mod 10)] - x[10l+((j+l+2) mod 10)])))] |0⟩^(⊗10)

    Note: The circuit is constructed with the assumption that the input dimension is exactly 80 and the simulator uses 10 qubits.
    """

    def __init__(self, n_qubits: int, alpha: float = np.pi/6, beta: float = np.pi/4, gamma: float = np.pi/8, kappa: float = np.pi/3) -> None:
        """
        Initialize the Feature Pair Interaction Enhanced Map with Dynamic Permutations.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the current simulator).
            alpha (float): Scaling factor for the RX rotation encoding individual features (default: pi/6).
            beta (float): Scaling factor for the RZ rotation encoding individual features (default: pi/4).
            gamma (float): Scaling factor for the RY rotation encoding individual features (default: pi/8).
            kappa (float): Scaling factor for the extra RX rotation capturing feature pair differences (default: pi/3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # There are 8 blocks (layers) because 80 features are partitioned into blocks of 10 features each
        self.num_layers: int = 8
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.kappa: float = kappa

    def apply_cyclic_permutation(self, shift: int = 1) -> None:
        """
        Apply a cyclic permutation on the qubit register using SWAP gates.

        This method performs a cyclic left-shift of the qubit order by 'shift' positions.

        Args:
            shift (int): Number of positions to cyclically shift (default: 1).
        """
        # Perform the cyclic permutation 'shift' times
        for _ in range(shift):
            # Swapping adjacent qubits will shift the qubit register to the left by one position
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
            # To complete the cycle, swap the first and last qubit
            qml.SWAP(wires=[self.n_qubits - 1, 0])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The 80-dimensional input x is partitioned into 8 blocks of 10 features each. In each layer l (0 <= l < 8), for each qubit j (0 <= j < 10):
          - Apply RX, RZ, and RY rotations using the feature x[10*l + j] scaled by alpha, beta, and gamma respectively.
          - Apply an extra RX rotation with angle = kappa * (x[10*l + j'] - x[10*l + j'']), where the pair (j', j'') is
            chosen in a cyclic manner: j' = (j + l + 1) mod 10 and j'' = (j + l + 2) mod 10.

        After the rotations, the entanglement stage is executed as follows:
          1. Nearest-neighbor entanglement via CZ gates in a ring topology.
          2. A diagonal entanglement block via CZ gates pairing qubits separated by n_qubits/2.
          3. In the designated layer (here, when l == 4), an additional fully connected entanglement block is applied across all qubit pairs.

        Finally, between layers (except after the last layer), a dynamic permutation operator is applied via a cyclic permutation
        to reorder the qubits and ensure exhaustive inter-qubit interactions.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Iterate over each layer (block); each block uses 10 consecutive features
        for l in range(self.num_layers):
            # Encode features and feature pair interactions for each qubit
            for qubit in range(self.n_qubits):
                # Compute the index for the main feature corresponding to qubit 'qubit' in block 'l'
                base_index: int = 10 * l + qubit
                feature_val: float = x[base_index]

                # Fixed sequence of rotations: RX, then RZ, then RY with scaling factors alpha, beta, gamma
                qml.RX(phi=self.alpha * feature_val, wires=[qubit])
                qml.RZ(phi=self.beta * feature_val, wires=[qubit])
                qml.RY(phi=self.gamma * feature_val, wires=[qubit])

                # Extra rotation capturing interaction between a cyclically determined pair of features
                # Determine paired indices in the block (cyclic shift based on the layer number)
                extra_index1: int = 10 * l + ((qubit + l + 1) % self.n_qubits)
                extra_index2: int = 10 * l + ((qubit + l + 2) % self.n_qubits)
                extra_angle: float = self.kappa * (x[extra_index1] - x[extra_index2])
                qml.RX(phi=extra_angle, wires=[qubit])

            # Entanglement stage
            # 1. Nearest-neighbor entanglement using a ring of CZ gates
            for i in range(self.n_qubits):
                next_qubit: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_qubit])

            # 2. Diagonal entanglement block: pair qubits separated by n_qubits/2
            half: int = self.n_qubits // 2
            for i in range(half):
                target: int = i + half
                if target < self.n_qubits:
                    qml.CZ(wires=[i, target])

            # 3. Fully connected entanglement block in the designated layer (here, layer 4)
            if l == 4:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])

            # Dynamic permutation between layers using a balanced cyclic scheme
            # Apply the permutation only if this is not the final layer
            if l < self.num_layers - 1:
                # Define a shift amount that changes with the layer index
                shift: int = (l + 1) % self.n_qubits
                if shift > 0:
                    self.apply_cyclic_permutation(shift=shift)
