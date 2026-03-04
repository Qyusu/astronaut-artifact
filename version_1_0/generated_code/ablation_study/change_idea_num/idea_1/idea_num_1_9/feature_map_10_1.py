import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SymmetricDualExtraEntanglementFeatureMap(BaseFeatureMap):
    """Symmetric Dual Extra Entanglement Feature Map.

    This feature map takes an 80-dimensional PCA-sorted input vector, reorders it using a pure round-robin
    strategy, and partitions it into eight disjoint blocks of 10 features each. Each block is encoded into a
    dedicated layer on a 10-qubit device. For each block l, a block-specific scaling factor s_l (determined
    offline via calibration) modulates the rotation angles as s_l * 2π * x. 

    In odd-numbered layers (1-indexed), every qubit undergoes an Rx(s_l·2πx) rotation followed by an
    Rz(s_l·2πx) rotation. A ring entanglement pattern is applied via CZ gates connecting each qubit to its
    neighbor in a cyclic manner, and an extra CZ gate (connecting qubit 1 to qubit 3 in 1-indexing, i.e.,
    wires 0 and 2 in 0-indexing) is applied to capture higher-order local correlations.

    In even-numbered layers, the rotation order is reversed (Rz then Rx) and a star entanglement pattern is
    implemented by entangling the central qubit with all the others. In addition, an extra CZ gate (connecting
    qubit 2 to qubit 4 in 1-indexing, i.e., wires 1 and 3 in 0-indexing) is applied to symmetrically enhance
    the local entanglement.

    A stitching operator is applied after each layer (except the final one) as a CZ gate connecting the last
    qubit (wire 9) of the current layer to the first qubit (wire 0) of the subsequent layer, thereby fusing
    inter-block representations without over-entangling the circuit.

    Overall, the feature map constructs the state
        |Φ(x)⟩ = U₈ · S₇ · U₇ · ... · S₁ · U₁ |0⟩^(⊗10),
    where Uₗ is defined depending on the layer parity and Sₗ = CZ between the last and first qubits.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, block_scalings: np.ndarray = None) -> None:
        """Initialize the Symmetric Dual Extra Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            block_scalings (np.ndarray): An array of block-specific scaling factors of length n_layers. Each factor s_l
                                          modulates rotations in the corresponding block as s_l * 2π * x.
                                          If None, a default vector with all entries set to 0.6 is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.expected_dim: int = self.n_layers * self.n_qubits  # Should be 80 for default parameters

        if block_scalings is None:
            # Use default scaling factor of 0.6 for all blocks if not provided
            self.block_scalings = np.full((self.n_layers,), 0.6)
        else:
            if len(block_scalings) != self.n_layers:
                raise ValueError(f"Block scaling factors must have length {self.n_layers}, but got {len(block_scalings)}.")
            self.block_scalings = np.array(block_scalings)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Symmetric Dual Extra Entanglement Feature Map.

        The input vector x (of shape (expected_dim,)) is assumed to be PCA-sorted. It is first reordered
        using a pure round-robin strategy to obtain x", which evenly distributes the features into eight
        blocks. Each block corresponds to a layer on a 10-qubit device.

        For each layer l (1-indexed):
          - If l is odd:
              * Each qubit undergoes an Rx(s_l·2π·x) rotation followed by an Rz(s_l·2π·x) rotation.
              * A ring entanglement is applied by executing CZ gates between adjacent qubits in a cyclic manner.
              * An extra CZ gate is applied connecting qubit 1 to qubit 3 (0-indexed: wires [0, 2]).
          - If l is even:
              * Each qubit undergoes an Rz(s_l·2π·x) rotation followed by an Rx(s_l·2π·x) rotation.
              * A star entanglement pattern is applied by entangling the central qubit with all other qubits.
              * An extra CZ gate is applied connecting qubit 2 to qubit 4 (0-indexed: wires [1, 3]).

        After each layer (except the final one), a stitching operator is applied via a CZ gate connecting the
        last qubit (wire n_qubits - 1) of the current layer to the first qubit (wire 0) of the next layer.

        Args:
            x (np.ndarray): Input data array of shape (expected_dim,). For default parameters, x should have 80 entries.

        Raises:
            ValueError: If the input dimension does not match the expected dimension.
        """
        if x.shape[0] != self.expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.expected_dim} features, but got {x.shape[0]}.")

        # Reorder the input using a pure round-robin strategy
        # This will allocate features into blocks: block 0 gets x[0], x[8], x[16], ..., block 1 gets x[1], etc.
        x_rr = np.concatenate([x[i:self.expected_dim:self.n_layers] for i in range(self.n_layers)])

        # Process each layer (block)
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            s_l = self.block_scalings[layer]  # Block-specific scaling factor

            # Apply single-qubit rotations for the current block
            for qubit in range(self.n_qubits):
                angle = s_l * 2 * np.pi * x_rr[start_idx + qubit]
                if (layer + 1) % 2 == 1:
                    # Odd layer: apply Rx then Rz
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # Even layer: apply Rz then Rx
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])

            # Apply entanglement pattern based on layer parity
            if (layer + 1) % 2 == 1:
                # Odd layer: Ring entanglement
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
                # Extra entanglement: connect qubit 1 to qubit 3 (0-indexed: wires [0, 2])
                qml.CZ(wires=[0, 2])
            else:
                # Even layer: Star entanglement
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
                # Extra entanglement: connect qubit 2 to qubit 4 (0-indexed: wires [1, 3])
                qml.CZ(wires=[1, 3])

            # Apply the stitching operator between consecutive layers (except the final layer)
            if layer < self.n_layers - 1:
                # Stitching: CZ gate connecting the last qubit of the current layer (wire n_qubits - 1)
                # to the first qubit of the next layer (wire 0)
                qml.CZ(wires=[self.n_qubits - 1, 0])
