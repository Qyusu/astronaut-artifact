import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# New imports can be added below this line if needed
from typing import List, Optional


class SeedFeatureMap(BaseFeatureMap):
    """
    Simplified Dual Re-uploading with Mixed-Order Final Rotation Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers (each of 10 features) mapped onto qubits.
    For each layer l (l = 1,..., 8), every qubit j is encoded via three rotations applied in the order:
        R_Z, then R_X, and finally R_Y, with rotation angle computed as:
            angle = π * s(l) * x_{10*(l-1)+j}
    where s(l) is the layer-specific scaling factor.
    
    After each layer, local entanglement is introduced with adjacent CNOT gates.
    A butterfly network is then applied globally, consisting of:
        a) a set of CNOT gates connecting the first half and the second half of qubits, and
        b) additional CNOT connections defined by the set B (default: {(1,4), (2,5), (6,9), (7,10)} in 1-indexed notation, or equivalently {(0,3), (1,4), (5,8), (6,9)} in 0-index).
    
    A first re-uploading stage re-encodes the middle block (features 41–50) using a different rotation order (R_Y, then R_Z, then R_X) and a fixed offset δ_mid,
    with rotation angles computed as π * s_mid * (x + δ_mid).
    Finally, a second (simplified) re-uploading stage reintroduces the final block (features 71–80) using a single R_Y rotation
    with its own fixed offset δ_final and scaling factor s_final.

    All parameters (scaling factors and offsets) are fixed and may be calibrated offline.

    Note: This implementation assumes that the input x is an 80-dimensional NumPy array and that the circuit operates on 10 qubits (n_qubits=10).
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, scaling_factors: Optional[List[float]] = None,
                 s_mid: float = 1.0, delta_mid: float = 0.1, s_final: float = 1.0, delta_final: float = 0.1,
                 B: Optional[List[tuple]] = None) -> None:
        """Initialize the Simplified Dual Re-uploading Feature Map with Mixed-Order Final Rotation.

        Args:
            n_qubits (int): Number of qubits. Typically n_qubits=10 for this design.
            n_layers (int, optional): Number of layers. Default is 8 (implying 80 input features).
            scale (float, optional): Global multiplier for rotation angles (default π).
            scaling_factors (Optional[List[float]], optional): List of layer-specific scaling factors s(l) for l = 1...n_layers.
                If None and n_layers equals 8, defaults to [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5].
            s_mid (float, optional): Scaling factor for the block 5 re-uploading stage. Default is 1.0.
            delta_mid (float, optional): Fixed offset for block 5 re-uploading stage. Default is 0.1.
            s_final (float, optional): Scaling factor for the block 8 (final) re-uploading stage. Default is 1.0.
            delta_final (float, optional): Fixed offset for the final re-uploading stage. Default is 0.1.
            B (Optional[List[tuple]], optional): List of additional CNOT connectivity pairs for the butterfly network.
                If None and n_qubits==10, defaults to [(0, 3), (1, 4), (5, 8), (6, 9)] (using 0-indexing).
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

        # Set butterfly connectivity pairs; default provided for n_qubits == 10
        if B is None and n_qubits == 10:
            # In 0-indexing, the pairs correspond to (1,4), (2,5), (6,9), (7,10) in 1-indexing
            self.B = [(0, 3), (1, 4), (5, 8), (6, 9)]
        else:
            self.B = B

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Dual Re-uploading with Mixed-Order Final Rotation Feature Map.

        The input x is expected to be an 80-dimensional array (n_layers * n_qubits elements).

        Circuit construction follows these steps:
          1. Main Encoding Layers:
             For each layer l, encode 10 features with rotations:
                R_Z -> R_X -> R_Y  with angle = π * s(l) * x_feature.
             Followed by a local entanglement block of adjacent CNOT gates.

          2. Global Butterfly Entanglement:
             a. For the first half of the qubits, apply CNOT between qubit i and qubit i + n_qubits/2.
             b. Apply additional CNOTs as specified by connectivity set B.

          3. Block 5 Re-uploading Stage (features 41–50; indices 40–49):
             For each qubit, re-encode using rotations in the order:
                R_Y -> R_Z -> R_X, with angle = π * s_mid * (x + δ_mid).

          4. Block 8 Re-uploading Stage (features 71–80; indices 70–79):
             For each qubit, apply a single R_Y rotation with angle = π * s_final * (x + δ_final).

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
                current_feature = x[start_idx + qubit]
                angle = self.scale * self.scaling_factors[layer] * current_feature
                # Apply rotations in the order: R_Z, then R_X, then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            # Local entanglement among qubits via adjacent CNOT gates
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

        # 2. Global Butterfly Entanglement
        half = self.n_qubits // 2
        # a. Connect each qubit in the first half with its corresponding qubit in the second half
        for i in range(half):
            qml.CNOT(wires=[i, i + half])
        
        # b. Additional butterfly connections from the specified set B
        if self.B is not None:
            for (p, q) in self.B:
                qml.CNOT(wires=[p, q])

        # 3. Block 5 Re-uploading Stage (features 41–50; indices 40–49)
        block5_start = 40
        for qubit in range(self.n_qubits):
            feature_val = x[block5_start + qubit]
            angle_mid = self.scale * self.s_mid * (feature_val + self.delta_mid)
            # Rotation order: R_Y, then R_Z, then R_X
            qml.RY(phi=angle_mid, wires=qubit)
            qml.RZ(phi=angle_mid, wires=qubit)
            qml.RX(phi=angle_mid, wires=qubit)

        # 4. Block 8 Re-uploading Stage (features 71–80; indices 70–79)
        block8_start = 70
        for qubit in range(self.n_qubits):
            feature_val = x[block8_start + qubit]
            angle_final = self.scale * self.s_final * (feature_val + self.delta_final)
            # Only a single rotation R_Y is applied in the final stage
            qml.RY(phi=angle_final, wires=qubit)
