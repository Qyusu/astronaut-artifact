import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual Re-uploading with Block 5 and 8 via Butterfly Global CNOT.

    This feature map encodes an 80-dimensional PCA-reduced input onto a 10-qubit system using 8 layers.
    For each layer l, a block of 10 features is encoded using a uniform triple rotation sequence. The rotations
    are applied as qml.RZ, then qml.RX, then qml.RY with an angle computed as:
        angle = π * s(l) * x
    which effectively implements the rotation order R_Y R_X R_Z (due to the standard right-to-left operator
    application).

    Local entanglement is introduced by applying adjacent CNOT gates after encoding each layer. Global
    entanglement is provided by a butterfly network: connecting qubits in the first half with those in the
    second half and further interconnecting qubits using an additional connectivity set B (defaulting to
    {(1,4), (2,5), (6,9), (7,10)} in 1-indexed notation, or [(0,3), (1,4), (5,8), (6,9)] in 0-indexed form).

    To boost the kernel expressiveness, a dual re-uploading strategy is applied:
      - The first re-uploading stage targets the middle block (block 5, features 41–50, indices 40–49),
        using a distinct rotation order R_X → R_Z → R_Y. This is implemented by calling the rotations in the
        reverse order (i.e. qml.RY then qml.RZ then qml.RX) so that the effective operation is R_X R_Z R_Y.
      - The final re-uploading stage reintroduces the final block (block 8, features 71–80, indices 70–79),
        using the rotation order R_Y → R_Z → R_X. In code, this is implemented by calling qml.RX then
        qml.RZ then qml.RY, yielding the effective product R_Y R_Z R_X.

    Hyperparameters for the scaling factors and offsets in the re-uploading stages are fixed and intended
    to be pre-calibrated. Although the design is independent of the number of qubits, this implementation
    is set up for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, scaling_factors: list = None,
                 s_mid: float = 1.0, delta_mid: float = 0.1, s_final: float = 1.0, delta_final: float = 0.1,
                 B: list = None) -> None:
        """Initialize the Dual Re-uploading Feature Map with Block 5 and Block 8 enhancements.

        Args:
            n_qubits (int): Number of qubits. For this design, typically n_qubits = 10.
            n_layers (int, optional): Number of layers; default is 8 (implying 80 input features).
            scale (float, optional): Base multiplier for rotation angles (typically π). Default is np.pi.
            scaling_factors (list, optional): List of layer-specific scaling factors s(l) for l = 1..n_layers.
                                              If None and n_layers equals 8, defaults to [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5].
            s_mid (float, optional): Scaling factor for the block 5 re-upload stage. Default is 1.0.
            delta_mid (float, optional): Fixed offset for block 5 re-upload stage. Default is 0.1.
            s_final (float, optional): Scaling factor for the block 8 re-upload stage. Default is 1.0.
            delta_final (float, optional): Fixed offset for block 8 re-upload stage. Default is 0.1.
            B (list, optional): List of additional CNOT connectivity pairs for the butterfly network. 
                                If None and n_qubits == 10, defaults to [(0, 3), (1, 4), (5, 8), (6, 9)]
                                corresponding to {(1,4), (2,5), (6,9), (7,10)} in 1-indexed notation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.scale = scale

        if scaling_factors is None:
            if n_layers == 8:
                self.scaling_factors = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
            else:
                self.scaling_factors = [0.8 + 0.1 * i for i in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Length of scaling_factors ({len(scaling_factors)}) must equal n_layers ({n_layers}).")
            self.scaling_factors = scaling_factors

        self.s_mid = s_mid
        self.delta_mid = delta_mid
        self.s_final = s_final
        self.delta_final = delta_final

        # Set additional butterfly connectivity pairs
        if B is None and n_qubits == 10:
            # Default B in 0-indexing corresponding to {(1,4), (2,5), (6,9), (7,10)}
            self.B = [(0, 3), (1, 4), (5, 8), (6, 9)]
        else:
            self.B = B

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dual Re-uploading Feature Map with Block 5 and Block 8 re-upload stages.
        
        The input x is expected to be an 80-dimensional array (n_layers * n_qubits elements).
        
        Circuit construction:
          1. Main Encoding Layers:
             For each layer l (0 to 7), encode a block of 10 features using rotations with angle = π * s(l) * x.
             The rotations are applied as: qml.RZ, then qml.RX, then qml.RY, implementing an effective order of R_Y R_X R_Z.
             A local entanglement block is applied via adjacent CNOT gates.
          2. Global Butterfly Entanglement:
             a. For i in 0 to n_qubits/2 - 1, apply CNOT between qubit i and qubit i+n_qubits/2.
             b. Apply additional CNOTs as specified by the connectivity set B.
          3. Block 5 Re-upload Stage (features 41–50, indices 40–49):
             For each qubit, re-encode using a distinct rotation order. The desired effective order is R_X R_Z R_Y,
             which is implemented by calling: qml.RY, then qml.RZ, then qml.RX, with angle = π * s_mid * (x + δ_mid).
          4. Block 8 Re-upload Stage (features 71–80, indices 70–79):
             For each qubit, re-encode using the rotation order that effectively is R_Y R_Z R_X,
             implemented by calling: qml.RX, then qml.RZ, then qml.RY, with angle = π * s_final * (x + δ_final).
        
        Args:
            x (np.ndarray): Input data array of shape (n_layers * n_qubits,). For default settings, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # 1. Main Encoding Layers
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = self.scale * self.scaling_factors[layer] * x[start_idx + qubit]
                # Apply rotations in the order: R_Z, then R_X, then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            # Local entanglement: chain adjacent qubits via CNOTs
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
        
        # 2. Global Butterfly Entanglement
        # a. Connect first half qubits to second half
        half = self.n_qubits // 2
        for i in range(half):
            qml.CNOT(wires=[i, i + half])
        
        # b. Additional butterfly connections from set B
        if self.B is not None:
            for (p, q) in self.B:
                qml.CNOT(wires=[p, q])
        
        # 3. Block 5 Re-upload Stage (features 41–50; indices 40–49)
        block5_start = 40
        for qubit in range(self.n_qubits):
            angle_mid = self.scale * self.s_mid * (x[block5_start + qubit] + self.delta_mid)
            # For block 5, desired effective rotation: R_X → R_Z → R_Y
            # To achieve this, we apply the gates in reverse order: qml.RY, then qml.RZ, then qml.RX
            qml.RY(phi=angle_mid, wires=qubit)
            qml.RZ(phi=angle_mid, wires=qubit)
            qml.RX(phi=angle_mid, wires=qubit)
        
        # 4. Block 8 Re-upload Stage (features 71–80; indices 70–79)
        block8_start = 70
        for qubit in range(self.n_qubits):
            angle_final = self.scale * self.s_final * (x[block8_start + qubit] + self.delta_final)
            # For block 8, desired effective rotation: R_Y → R_Z → R_X
            # To achieve this, we apply the gates in reverse order: qml.RX, then qml.RZ, then qml.RY
            qml.RX(phi=angle_final, wires=qubit)
            qml.RZ(phi=angle_final, wires=qubit)
            qml.RY(phi=angle_final, wires=qubit)
