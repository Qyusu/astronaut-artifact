import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# New imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Deep Hierarchical Encoding with Overlap and Hybrid Alternating Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 qubit blocks. The first qubit encodes features 1–8,
    while each subsequent qubit encodes a block composed of 1 overlapping feature from the previous block and 8 new features.
    In odd-numbered layers (1, 3, …), the encoding on each qubit is performed by applying an RY rotation followed by an RZ rotation.
    In even-numbered layers (2, 4, …), the order is reversed (RZ then RY). The rotation angles are scaled by precomputed
    factors (alpha and beta) that modulate the input data. After local encoding, an entanglement layer is applied that alternates
    between a cyclic ring entanglement (in odd layers) and a fully-connected entanglement (in even layers).

    The circuit implements the following operation:

        |Φ(x)⟩ = (∏_{l=1}^{L} U_ent^(l) ⨂_{i=1}^{10} ∏_{j=1}^{N_i} [
                     { RY(α_{i,j}·x_{f(i,j)}) RZ(β_{i,j}·x_{f(i,j)}) if l odd
                       RZ(β_{i,j}·x_{f(i,j)}) RY(α_{i,j}·x_{f(i,j)}) if l even }
                 ]) |0⟩^(⊗10),

    where for qubit 1, N₁ = 8 with f(1,j) = j, and for qubits 2,…,10, Nᵢ = 9 with f(i,1) = 8·(i-1) and f(i,j) = 8·(i-1) + j - 1 for j = 2,…,9.
    The entanglement operator U_ent alternates between U_ring (cyclic ring entanglement) in odd layers and U_FC (fully-connected
    entanglement) in even layers.
    """

    def __init__(self, n_qubits: int, n_layers: int = 2, alpha_vals: list = None, beta_vals: list = None) -> None:
        """
        Initialize the Deep Hierarchical Encoding with Overlap and Hybrid Alternating Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. This feature map is designed for a 10-qubit system.
            n_layers (int, optional): Number of encoding-entanglement layers. Defaults to 2.
            alpha_vals (list, optional): A nested list of scaling factors for RY rotations.
                For qubit 1, a list of 8 factors; for qubits 2–10, lists of 9 factors each. Defaults to all 1.0.
            beta_vals (list, optional): A nested list of scaling factors for RZ rotations.
                For qubit 1, a list of 8 factors; for qubits 2–10, lists of 9 factors each. Defaults to all 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # This feature map is designed for a 10-qubit system with an 80-dimensional input vector.
        if self.n_qubits != 10:
            raise ValueError("Deep Hierarchical Encoding with Overlap is implemented for a 10-qubit system.")

        # Initialize scaling factors for rotations if not provided
        if alpha_vals is None:
            # For the first qubit: 8 factors, for subsequent qubits: 9 factors each
            self.alpha_vals = [[1.0] * 8] + [[1.0] * 9 for _ in range(1, self.n_qubits)]
        else:
            if len(alpha_vals) != self.n_qubits:
                raise ValueError(f"alpha_vals must be a list of length {self.n_qubits}.")
            if len(alpha_vals[0]) != 8:
                raise ValueError("For qubit 1, alpha_vals must contain 8 scaling factors.")
            for i in range(1, self.n_qubits):
                if len(alpha_vals[i]) != 9:
                    raise ValueError(f"For qubit {i+1}, alpha_vals must contain 9 scaling factors.")
            self.alpha_vals = alpha_vals

        if beta_vals is None:
            self.beta_vals = [[1.0] * 8] + [[1.0] * 9 for _ in range(1, self.n_qubits)]
        else:
            if len(beta_vals) != self.n_qubits:
                raise ValueError(f"beta_vals must be a list of length {self.n_qubits}.")
            if len(beta_vals[0]) != 8:
                raise ValueError("For qubit 1, beta_vals must contain 8 scaling factors.")
            for i in range(1, self.n_qubits):
                if len(beta_vals[i]) != 9:
                    raise ValueError(f"For qubit {i+1}, beta_vals must contain 9 scaling factors.")
            self.beta_vals = beta_vals

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Deep Hierarchical Encoding with Overlap and Hybrid Alternating Entanglement feature map.

        The circuit partitions the 80-dimensional input vector into 10 blocks assigned to 10 qubits as follows:
          - Qubit 1 encodes features 1–8 (indices 0–7).
          - Qubits 2–10 encode 9 features each, where the first feature is an overlap with the end of the previous block.
            For qubit i (i ≥ 2), the block is defined in 1-indexed notation as: f(i,1) = 8·(i-1) and f(i,j) = 8·(i-1) + j - 1 for j = 2,…,9.
            Converting to 0-indexing, for qubit i (with i starting at 0 for the first qubit):
              • For qubit 0: use indices 0 to 7.
              • For qubit i (i ≥ 1): use indices [8*i - 1] concatenated with range(8*i, 8*i + 8).

        In odd-numbered layers (layer 1, 3, …), the rotations are applied as RY (scaled by alpha) then RZ (scaled by beta).
        In even-numbered layers (layer 2, 4, …), the order is reversed: RZ then RY.

        Following the local rotations, an entanglement layer is applied:
          - In odd layers: a cyclic ring entanglement is implemented using CNOT gates between neighboring qubits and closing the loop.
          - In even layers: a fully-connected entanglement is implemented using CNOT gates between every unique pair of qubits.

        Args:
            x (np.ndarray): Input data sample as an 80-dimensional vector.

        Raises:
            ValueError: If the input vector is not 80-dimensional.
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Repeat the encoding and entanglement procedure for each layer
        for layer in range(self.n_layers):
            # Determine layer parity: odd layers (1, 3, ...) use RY then RZ; even layers (2, 4, ...) use RZ then RY.
            odd_layer = (layer % 2 == 0)  # layer index 0 corresponds to layer 1 (odd)

            # Local encoding for each qubit
            for qubit in range(self.n_qubits):
                # Determine the block of feature indices for this qubit
                if qubit == 0:
                    # For the first qubit: use features indices 0 to 7
                    block_indices = list(range(0, 8))
                else:
                    # For qubits 2–10: first feature is the overlap from the previous block, followed by 8 new features
                    block_indices = [8 * qubit - 1] + list(range(8 * qubit, 8 * qubit + 8))

                # Apply rotations for each feature in the block
                for j, feature_idx in enumerate(block_indices):
                    # Compute the rotation angle by scaling the feature value
                    angle = x[feature_idx]
                    if odd_layer:
                        # Odd-numbered layer: apply RY then RZ
                        qml.RY(phi=self.alpha_vals[qubit][j] * angle, wires=[qubit])
                        qml.RZ(phi=self.beta_vals[qubit][j] * angle, wires=[qubit])
                    else:
                        # Even-numbered layer: apply RZ then RY
                        qml.RZ(phi=self.beta_vals[qubit][j] * angle, wires=[qubit])
                        qml.RY(phi=self.alpha_vals[qubit][j] * angle, wires=[qubit])

            # Apply the entanglement layer for this layer
            if odd_layer:
                # Cyclic ring entanglement: link neighboring qubits and close the loop
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Fully-connected entanglement: apply CNOT between every unique pair of qubits
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, j])
