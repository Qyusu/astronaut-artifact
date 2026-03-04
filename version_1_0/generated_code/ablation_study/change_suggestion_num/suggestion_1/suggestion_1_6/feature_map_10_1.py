import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Streamlined Dual Re-uploading with Butterfly Global CNOT Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input onto an n_qubits system (executed on a 10-qubit simulator by default).
    The input is divided into 8 layers (each handling 10 features). For each layer l, every qubit is rotated by a triple rotation
    sequence with angles computed as:

       angle = π * s(l) * feature

    The rotations in the main encoding are applied sequentially as:
       R_Z → R_X → R_Y   (which effectively implements the product R_Y R_X R_Z).
    After each layer, adjacent qubits are entangled via CNOT gates. A global butterfly entanglement network is then applied:
       first connecting qubits in the first half with the corresponding qubits in the second half, and then
       adding extra connections defined by a set B (defaulting to [(0,3), (1,4), (5,8), (6,9)] in 0-indexing).

    To enhance expressiveness, two re-uploading stages are appended:
      1. Block 5 re-uploading stage (features 41–50, indices 40–49):
         Each qubit is re-encoded using a fixed offset δ_mid and an angle computed as
             π * s_mid * (x + δ_mid),
         with rotations applied in the order R_Y → R_Z → R_X.
      2. Block 8 re-uploading stage (features 71–80, indices 70–79):
         Each qubit is re-encoded similarly with a fixed offset δ_final and a scaling factor s_final,
         using the same rotation order R_Y → R_Z → R_X.

    All parameters (scaling factors and offsets) are fixed and intended to be calibrated offline.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, scaling_factors: list = None,
                 s_mid: float = 1.0, delta_mid: float = 0.1, s_final: float = 1.0, delta_final: float = 0.1,
                 B: list = None) -> None:
        """Initialize the Streamlined Dual Re-uploading Feature Map with Butterfly Global CNOT.

        Args:
            n_qubits (int): Number of qubits. For this design, typically n_qubits = 10.
            n_layers (int, optional): Number of layers; default is 8 (implying 80 input features).
            scale (float, optional): Multiplier for rotation angles (typically π). Default is np.pi.
            scaling_factors (list, optional): List of layer-specific scaling factors s(l) for l = 1...n_layers.
                                              If None and n_layers equals 8, defaults to [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5].
            s_mid (float, optional): Scaling factor for the block 5 re-upload stage. Default is 1.0.
            delta_mid (float, optional): Fixed offset for block 5 re-upload stage. Default is 0.1.
            s_final (float, optional): Scaling factor for the block 8 re-upload stage. Default is 1.0.
            delta_final (float, optional): Fixed offset for block 8 re-upload stage. Default is 0.1.
            B (list, optional): List of additional CNOT connectivity pairs for the butterfly network.
                                If None and n_qubits == 10, defaults to [(0, 3), (1, 4), (5, 8), (6, 9)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.scale = scale

        # Set default scaling factors if not provided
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
            # Default B in 0-indexed notation corresponding to {(1,4), (2,5), (6,9), (7,10)}
            self.B = [(0, 3), (1, 4), (5, 8), (6, 9)]
        else:
            self.B = B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Streamlined Dual Re-uploading Feature Map.

        The input x is expected to be an 80-dimensional array (n_layers * n_qubits elements).

        Circuit construction:
          1. Main Encoding Layers:
             For each layer l, encode 10 features using rotations with angle = π * s(l) * feature.
             The rotations are applied in the order: qml.RZ, then qml.RX, then qml.RY (effectively R_Y R_X R_Z).
             A local entanglement block is applied via adjacent CNOT gates.

          2. Global Butterfly Entanglement:
             a. For i in range(n_qubits/2), apply CNOT between qubit i and qubit i + n_qubits/2.
             b. Apply additional CNOTs as specified by the connectivity set B.

          3. Block 5 Re-upload Stage (features 41–50; indices 40–49):
             For each qubit, re-encode using angle = π * s_mid * (x + δ_mid) with rotations applied in the order:
             qml.RY, then qml.RZ, then qml.RX.

          4. Block 8 Re-upload Stage (features 71–80; indices 70–79):
             For each qubit, re-encode using angle = π * s_final * (x + δ_final) with the same rotation order:
             qml.RY, then qml.RZ, then qml.RX.

        Args:
            x (np.ndarray): Input data array of shape (n_layers * n_qubits,).
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # 1. Main Encoding Layers
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = self.scale * self.scaling_factors[layer] * x[start_idx + qubit]
                # Apply rotations: R_Z then R_X then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            # Local entanglement: apply CNOT gates between adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

        # 2. Global Butterfly Entanglement
        half = self.n_qubits // 2
        # a. Connect each qubit in the first half with its counterpart in the second half
        for i in range(half):
            qml.CNOT(wires=[i, i + half])
        
        # b. Additional butterfly connections using the extra connectivity set B
        if self.B is not None:
            for (p, q) in self.B:
                qml.CNOT(wires=[p, q])

        # 3. Block 5 Re-upload Stage (features 41–50; indices 40–49)
        block5_start = 40
        for qubit in range(self.n_qubits):
            angle_mid = self.scale * self.s_mid * (x[block5_start + qubit] + self.delta_mid)
            # Re-upload with rotation order: R_Y, then R_Z, then R_X
            qml.RY(phi=angle_mid, wires=qubit)
            qml.RZ(phi=angle_mid, wires=qubit)
            qml.RX(phi=angle_mid, wires=qubit)

        # 4. Block 8 Re-upload Stage (features 71–80; indices 70–79)
        block8_start = 70
        for qubit in range(self.n_qubits):
            angle_final = self.scale * self.s_final * (x[block8_start + qubit] + self.delta_final)
            # Re-upload with the same rotation order: R_Y, then R_Z, then R_X
            qml.RY(phi=angle_final, wires=qubit)
            qml.RZ(phi=angle_final, wires=qubit)
            qml.RX(phi=angle_final, wires=qubit)
