import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class BlockSpecificScalingExtraOddEntanglementFeatureMap(BaseFeatureMap):
    """Block-Specific Scaling with Extra Odd-Layer Entanglement Feature Map.

    This feature map processes an 80-dimensional PCA-sorted input vector that is first reordered using a pure
    round-robin scheme and then partitioned into eight disjoint blocks of 10 features each. Each block is
    encoded on its own 10-qubit layer. For each block l, a block-specific scaling factor s_l (determined offline
    via cross-validation) modulates the rotation angles.

    In odd-numbered layers (1-indexed), each qubit undergoes an Rx(s_l·2πx) rotation followed by an Rz(s_l·2πx)
    rotation. These layers implement a standard ring entanglement via adjacent CZ gates and include an extra
    CZ gate connecting qubit 1 to qubit 3 (i.e. connecting wire 0 and wire 2 in 0-indexed notation).

    In even-numbered layers, the rotation order is reversed (Rz then Rx) and a star entanglement pattern is used
    to enhance global feature interactions.

    A stitching operator is applied after each layer (except the final one) in the form of a CZ gate connecting
    the last qubit of the current layer (wire 9) to the first qubit of the next layer (wire 0), thereby fusing
    inter-block representations.

    Overall, the feature map implements the unitary:
        |Φ(x)⟩ = U₈ · S₇ · U₇ · ... · S₁ · U₁ |0⟩^(⊗10),
    where U_l is defined as above and S_l = CZ between the last and first qubits.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, block_scalings: np.ndarray = None) -> None:
        """Initialize the Block-Specific Scaling with Extra Odd-Layer Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            block_scalings (np.ndarray): An array of block-specific scaling factors of length n_layers. Each factor s_l
                                          modulates rotations in the corresponding block as s_l · 2π · x.
                                          If None, a default vector of 0.6 for all blocks is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.expected_dim: int = self.n_layers * self.n_qubits  # Should be 80 for default parameters
        
        if block_scalings is None:
            # Use a default scaling factor of 0.6 for all blocks if not provided
            self.block_scalings = np.full((self.n_layers,), 0.6)
        else:
            if len(block_scalings) != self.n_layers:
                raise ValueError(f"Block scaling factors must have length {self.n_layers}, but got {len(block_scalings)}.")
            self.block_scalings = np.array(block_scalings)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block-Specific Scaling with Extra Odd-Layer Entanglement Feature Map.

        The input vector x (of shape (expected_dim,)) is first reordered using a pure round-robin scheme to yield x".
        It is then partitioned into n_layers disjoint blocks of n_qubits features each. For each layer l (1-indexed):
          - If l is odd:
              * Each qubit undergoes Rx(s_l·2π·x) followed by Rz(s_l·2π·x) rotations.
              * A ring entanglement is applied with CZ gates connecting each qubit to its neighbor cyclically.
              * Additionally, an extra CZ gate is applied connecting qubit 1 to qubit 3 (0-indexed: wire 0 to wire 2).
          - If l is even:
              * Each qubit undergoes Rz(s_l·2π·x) followed by Rx(s_l·2π·x) rotations.
              * A star entanglement pattern is implemented by connecting the central qubit (wire 0) to all other qubits.

        After each layer (except the final one), a stitching operator is applied via a CZ gate connecting the last qubit
        (wire n_qubits-1) of the current layer to the first qubit (wire 0) of the next layer.

        Args:
            x (np.ndarray): Input data array of shape (expected_dim,). For default parameters, x should have 80 entries.

        Raises:
            ValueError: If the input dimension does not match the expected dimension.
        """
        if x.shape[0] != self.expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.expected_dim} features, but got {x.shape[0]}.")
        
        # Reorder the input vector using a pure round-robin approach.
        # This distributes features evenly into n_layers blocks: block 0 takes x[0], x[8], ..., block 1 takes x[1], x[9], etc.
        x_rr = np.concatenate([x[i:self.expected_dim:self.n_layers] for i in range(self.n_layers)])
        
        # Process each layer (block) sequentially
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
                # Odd layer: Ring entanglement - connect each qubit to its neighbor cyclically
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
                # Extra entanglement: connect qubit 1 to qubit 3 (in 0-indexed: wire 0 to wire 2)
                qml.CZ(wires=[0, 2])
            else:
                # Even layer: Star entanglement - central qubit (wire 0) entangled with all other qubits
                for qubit in range(1, self.n_qubits):
                    qml.CZ(wires=[0, qubit])
            
            # Apply the stitching operator between consecutive layers (except after the final layer)
            if layer < self.n_layers - 1:
                # Stitching: CZ gate connecting the last qubit of the current layer (wire n_qubits-1) to the first qubit of the next layer (wire 0)
                qml.CZ(wires=[self.n_qubits - 1, 0])
