import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Above are the default imports. DO NOT REMOVE THEM.
# New imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Qubit-Specific Diversified Rotation Feature Map with Overlapping Encoding (Trial 3)

    In this feature map, the input vector is encoded using overlapping windows and qubit-specific rotation
    orders to induce heterogeneity in the quantum state representation. The 80-dimensional PCA-reduced input
    is segmented into 10 overlapping blocks, each consisting of 16 features selected with a stride of 8.
    This overlapping scheme ensures that each qubit processes not only its primary set of features but
    also benefits from shared context with adjacent blocks. Unlike uniform rotation sequences, each qubit
    is assigned a distinct non-commuting rotation permutation (for example, RX–RY–RZ, RY–RZ–RX, or RZ–RX–RY),
    which is repeated for the 16 rotation gates applied on that qubit. Each rotation gate's angle is given by
    β_i · 2π times the corresponding normalized feature value, where β_i is a qubit-specific fixed scaling factor.
    
    Following the rotation layers, a hybrid entanglement stage is executed in two tiers:
      1. Ladder entanglement: CNOT gates are applied between every pair of adjacent qubits.
      2. Shifted pairwise entanglement: Additional CNOT gates are applied between qubits starting from
         the second qubit (i.e., connecting qubits (2,3), (3,4), ..., (9,10) in 1-indexed notation).

    The overall unitary encoding can be expressed as:
        U_E^{hybrid} = [∏_{q=1}^{9} CNOT(q,q+1)] · [∏_{q=2}^{9} CNOT(q,q+1)],
    where the rotation encoding on each qubit is implemented as a product of 16 rotations in a qubit-specific order.

    Args:
        BaseFeatureMap: Base feature map class.
    """

    def __init__(self, n_qubits: int, betas: np.ndarray = None) -> None:
        """Initialize the Qubit-Specific Diversified Rotation Feature Map with Overlapping Encoding.

        Args:
            n_qubits (int): Number of qubits. For this design, the simulator uses 10 qubits.
            betas (np.ndarray, optional): A 1D array of scaling factors (β_i) for each qubit. If not provided,
                                          an array of ones is used. The length of betas must match n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Set beta values per qubit; default to ones if not provided
        if betas is None:
            self.betas = np.ones(n_qubits)
        else:
            if len(betas) != n_qubits:
                raise ValueError(f"Length of betas ({len(betas)}) must match n_qubits ({n_qubits}).")
            self.betas = betas

        # Define qubit-specific rotation orders by assigning each qubit a distinct permutation
        # of the rotation gates [RX, RY, RZ]. For example:
        #   If i mod 3 == 0: [RX, RY, RZ]
        #   If i mod 3 == 1: [RY, RZ, RX]
        #   If i mod 3 == 2: [RZ, RX, RY]
        self.rotation_orders = []
        for i in range(n_qubits):
            if i % 3 == 0:
                self.rotation_orders.append([qml.RX, qml.RY, qml.RZ])
            elif i % 3 == 1:
                self.rotation_orders.append([qml.RY, qml.RZ, qml.RX])
            else:
                self.rotation_orders.append([qml.RZ, qml.RX, qml.RY])

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Qubit-Specific Diversified Rotation Feature Map with Overlapping Encoding.
        
        The 80-dimensional input is partitioned into overlapping blocks using a sliding window with a window size of 16
        and a stride of 8. Thus, for each qubit, the block of features is defined as x^{(i)} = {x[s_i], ..., x[s_i+15]}
        with s_i = 8*i (0-indexed). If the input vector has fewer features than required (required_length = stride*(n_qubits-1) + window_size),
        it is padded with zeros; if longer, it is truncated.
        
        On each qubit, 16 rotation gates are applied following the qubit-specific order. The rotation angle
        for each gate is computed as: angle = β_i * 2π * (feature value).
        
        After the rotation layers, a hybrid entanglement stage is applied consisting of:
          Stage 1: Ladder entanglement, applying CNOT gates to every adjacent pair of qubits.
          Stage 2: Shifted pairwise entanglement, applying additional CNOT gates to qubits 1 to n_qubits-2 (0-indexed),
                   which corresponds to pairs (2,3), (3,4), ..., (9,10) in 1-indexed notation.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        window_size = 16
        stride = 8
        required_length = stride * (self.n_qubits - 1) + window_size  # For 10 qubits, required_length = 88

        # Pad with zeros if the input vector is shorter than required, or truncate if longer
        if x.shape[0] < required_length:
            pad_length = required_length - x.shape[0]
            x = np.pad(x, (0, pad_length), mode='constant')
        elif x.shape[0] > required_length:
            x = x[:required_length]

        # Apply qubit-specific rotations for each qubit using its overlapping block
        for qubit in range(self.n_qubits):
            start_idx = qubit * stride
            end_idx = start_idx + window_size
            block = x[start_idx:end_idx]
            # Retrieve the rotation order for this qubit
            rotation_order = self.rotation_orders[qubit]
            for j in range(window_size):
                # Compute the rotation angle from the corresponding feature
                angle = self.betas[qubit] * 2 * np.pi * block[j]
                # Select the rotation gate according to the qubit-specific permutation (cyclically)
                gate = rotation_order[j % 3]
                gate(phi=angle, wires=[qubit])
        
        # Hybrid entanglement stage
        
        # Stage 1: Ladder entanglement - apply CNOT gates between every adjacent pair of qubits
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])

        # Stage 2: Shifted pairwise entanglement - apply additional CNOT gates for qubits 1 to n_qubits-2 (0-indexed)
        for qubit in range(1, self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
