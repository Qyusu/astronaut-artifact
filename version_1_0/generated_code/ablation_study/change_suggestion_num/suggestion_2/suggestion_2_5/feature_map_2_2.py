import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Interleaved Dual-Block Global Entanglement Feature Map.

    This feature map splits an 80-dimensional PCA feature vector into two equal halves.
    For the first four layers (layers 0–3), the 40 features of block 1 are embedded into a 10-qubit circuit
    via fixed RY rotations, and for the remaining four layers (layers 4–7), the 40 features of block 2 are encoded
    via fixed RX rotations. In both cases, the rotation angle is given by π times the feature value.
    After each layer, a cyclic pattern of CZ gates is applied to entangle the 10 qubits locally.
    Then, a global entanglement stage cyclically couples the designated representative qubits (here chosen as wires
    0 to 7 corresponding to each layer) using CZ gates, followed by an additional cross-block entanglement step
    using fixed controlled-phase (CP) gates that couple corresponding representatives from the two blocks.

    Note: Although the design is independent of the number of qubits, this implementation is intended to be run on a
    10-qubit simulator.
    
    Args:
        BaseFeatureMap: Parent class for feature maps.
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for this design).
            cp_phase (float, optional): Fixed phase angle used in cross-block entanglement. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8  # Total number of layers
        self.n_features_per_layer: int = 10  # Each layer encodes 10 features; 8 layers × 10 = 80 features total
        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Interleaved Dual-Block Global Entanglement Feature Map.

        The 80-dimensional input vector is split into two halves (first 40 and last 40 features).
        Layers 0–3 use features from the first half and encode with RY rotations, while layers 4–7 use features from
        the second half with RX rotations. In each layer, after the local rotations on all 10 qubits, a cyclic
        entanglement is applied using CZ gates. After processing all layers, a global cyclic entanglement is applied
        among representative qubits (chosen as wires 0 to 7 for layers 0–7). Finally, an additional cross-block
        entanglement step couples the representatives from block 1 (layers 0–3) and block 2 (layers 4–7) with fixed
        controlled-phase gates.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Process each of the 8 layers separately
        for layer in range(self.n_layers):
            # Determine rotation axis and feature block based on layer index
            if layer < 4:
                # Block 1: layers 0-3 use RY rotations; features from the first half (indices 0 to 39)
                rotation_op = qml.RY
                block_offset: int = 0
            else:
                # Block 2: layers 4-7 use RX rotations; features from the second half (indices 40 to 79)
                rotation_op = qml.RX
                block_offset: int = 40

            # Compute the starting index for the current layer's features
            # Each layer uses 10 features
            layer_in_block: int = layer % 4  # layer index within its block (0 to 3)
            start_idx: int = block_offset + layer_in_block * self.n_features_per_layer

            # Local encoding: apply rotation to each of the 10 qubits
            for qubit in range(self.n_qubits):
                angle: float = np.pi * x[start_idx + qubit]
                rotation_op(phi=angle, wires=[qubit])

            # Local cyclic entanglement: apply CZ gates between neighboring qubits in a cyclic pattern
            for i in range(self.n_qubits):
                next_i: int = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_i])

        # Global entanglement stage: cyclically couple representative qubits from each layer
        # Here, we assume the representative qubit for layer l is assigned to wire l (for l = 0, ..., 7)
        for l in range(self.n_layers):
            next_l: int = (l + 1) % self.n_layers
            qml.CZ(wires=[l, next_l])

        # Additional cross-block entanglement: couple corresponding representatives from block 1 and block 2
        # Block 1 representatives are from layers 0-3 (wires 0-3) and block 2 representatives from layers 4-7 (wires 4-7)
        for k in range(4):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[k, k + 4])
