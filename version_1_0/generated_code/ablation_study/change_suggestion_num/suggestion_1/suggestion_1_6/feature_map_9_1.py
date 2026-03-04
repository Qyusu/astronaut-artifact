import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual Re-uploading with Block 4 and 8 via Butterfly Global CNOT with Fixed Phase Alignment and Correlation-Informed Connectivity.
    
    This feature map encodes an 80-dimensional input (obtained via PCA reduction) onto a 10-qubit circuit through 8 sequential layers.
    In each layer, 10 features are encoded using a fixed sequence of rotations (R_Z, then R_X, then R_Y) with layer-specific scaling
    factors s(l). Local entanglement is introduced after each layer by applying adjacent CNOT gates.
    
    After the 8 layers, a butterfly global entanglement network is applied. This is composed of two parts:
      1. Connecting qubits in the first half with those in the second half (i.e., for i = 0,...,4: CNOT between qubit i and i+5).
      2. Additional CNOT connections provided by a set B (which by default is set for a 10-qubit architecture as [(0,3), (1,4), (5,8), (6,9)]).
    
    To enrich the feature encoding and mitigate expressibility plateaus, two re-uploading stages are inserted:
      - Before the first re-uploading stage for block 4 (features 31–40; indices 30-39 in 0-indexing), a fixed phase alignment
        using R_Z(phi_mid) is applied. Then, the block is re-encoded with a modified rotation order (R_Z, then R_Y, then R_X),
        where the angles are given by π * s_mid * (x + δ_mid).
      - Similarly, before the final re-uploading stage for block 8 (features 71–80; indices 70-79), an R_Z(phi_final) phase alignment
        is applied, followed by re-encoding with the rotation order (R_Y, then R_Z, then R_X) with angles computed as π * s_final * (x + δ_final).
    
    All scaling factors and offsets are fixed and determined from the statistical properties of the PCA-reduced data.
    
    Note: Although the design is conceptually independent of the number of qubits, this implementation is intended to run on a
    10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, scaling_factors: list = None,
                 s_mid: float = 1.0, delta_mid: float = 0.1, phi_mid: float = 0.5,
                 s_final: float = 1.0, delta_final: float = 0.1, phi_final: float = 0.7, B: list = None) -> None:
        """Initialize the Dual Re-uploading Feature Map with Block 4 and 8 enhancements.
        
        Args:
            n_qubits (int): Number of qubits. For this design, typically n_qubits = 10.
            n_layers (int, optional): Number of layers; default is 8 (implying 80 input features).
            scale (float, optional): Base multiplier for rotation angles (typically π). Default is np.pi.
            scaling_factors (list, optional): List of layer-specific scaling factors s(l) for layers 1..n_layers.
                                              If None and n_layers equals 8, defaults to [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5].
            s_mid (float, optional): Scaling factor for the block 4 re-upload stage. Default is 1.0.
            delta_mid (float, optional): Fixed offset for block 4 re-upload stage. Default is 0.1.
            phi_mid (float, optional): Phase alignment angle for block 4 phase alignment. Default is 0.5.
            s_final (float, optional): Scaling factor for the block 8 re-upload stage. Default is 1.0.
            delta_final (float, optional): Fixed offset for block 8 re-upload stage. Default is 0.1.
            phi_final (float, optional): Phase alignment angle for block 8 phase alignment. Default is 0.7.
            B (list, optional): A list of additional CNOT connectivity pairs (tuples) for the global butterfly network.
                                If None and n_qubits == 10, defaults to [(0, 3), (1, 4), (5, 8), (6, 9)].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.scale = scale
        self.s_mid = s_mid
        self.delta_mid = delta_mid
        self.phi_mid = phi_mid
        self.s_final = s_final
        self.delta_final = delta_final
        self.phi_final = phi_final

        if scaling_factors is None:
            if n_layers == 8:
                self.scaling_factors = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
            else:
                self.scaling_factors = [0.8 + 0.1 * i for i in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Length of scaling_factors ({len(scaling_factors)}) must equal n_layers ({n_layers}).")
            self.scaling_factors = scaling_factors

        # Set the additional butterfly connectivity pairs
        if B is None and n_qubits == 10:
            self.B = [(0, 3), (1, 4), (5, 8), (6, 9)]
        else:
            self.B = B

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dual Re-uploading Feature Map with Block 4 and Block 8 enhancements.
        
        The input x is expected to be an 80-dimensional array (n_layers * n_qubits elements).
        
        Circuit construction:
          1. Main Encoding Layers:
             For each layer l (0-indexed 0 to 7), using the corresponding block of 10 features,
             apply rotations in the order: R_Z, then R_X, then R_Y with angle = π * s(l) * x.
             Follow each layer with local entanglement via adjacent CNOT gates.
          2. Global Butterfly Entanglement:
             a. Connect qubits i and i + n_qubits//2 for i = 0 to (n_qubits//2 - 1).
             b. Apply additional CNOT gates based on connectivity set B (if applicable).
          3. Block 4 Re-upload Stage (features indices 30 to 39):
             a. Phase alignment: Apply R_Z(phi_mid) on each qubit.
             b. Re-upload: For each qubit, apply rotations in the order R_Z, then R_Y, then R_X using angle = π * s_mid * (x + δ_mid),
                where x is taken from block 4.
          4. Block 8 Re-upload Stage (features indices 70 to 79):
             a. Phase alignment: Apply R_Z(phi_final) on each qubit.
             b. Final re-upload: For each qubit, apply rotations in the order R_Y, then R_Z, then R_X using angle = π * s_final * (x + δ_final),
                where x is taken from block 8.
        
        Args:
            x (np.ndarray): Input data array of shape (n_layers * n_qubits,). For default settings, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # 1. Main Encoding Layers
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            for qubit in range(self.n_qubits):
                feature_val = x[layer_start + qubit]
                angle = self.scale * self.scaling_factors[layer] * feature_val
                # Apply rotations in the order: R_Z, then R_X, then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            # Local entanglement: apply adjacent CNOT gates
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
        
        # 2. Global Butterfly Entanglement Network
        # a. Connect qubits from first half to second half
        for i in range(self.n_qubits // 2):
            qml.CNOT(wires=[i, i + self.n_qubits // 2])
        
        # b. Additional butterfly connections from set B (if defined)
        if self.n_qubits == 10 and self.B is not None:
            for (p, q) in self.B:
                qml.CNOT(wires=[p, q])
        
        # 3. Block 4 Re-upload Stage (features indices 30 to 39)
        # a. Phase alignment: apply fixed R_Z rotation with phi_mid on all qubits
        for qubit in range(self.n_qubits):
            qml.RZ(phi=self.phi_mid, wires=qubit)

        # b. Re-upload block 4: re-encode using features x[30] to x[39]
        block4_start = 30
        for qubit in range(self.n_qubits):
            feature_val = x[block4_start + qubit]
            angle_block4 = self.scale * self.s_mid * (feature_val + self.delta_mid)
            # Apply rotations in the order: R_Z, then R_Y, then R_X
            qml.RZ(phi=angle_block4, wires=qubit)
            qml.RY(phi=angle_block4, wires=qubit)
            qml.RX(phi=angle_block4, wires=qubit)
        
        # 4. Block 8 Re-upload Stage (features indices 70 to 79)
        # a. Phase alignment: apply fixed R_Z rotation with phi_final on all qubits
        for qubit in range(self.n_qubits):
            qml.RZ(phi=self.phi_final, wires=qubit)

        # b. Final re-upload block: re-encode using features x[70] to x[79]
        block8_start = 70
        for qubit in range(self.n_qubits):
            feature_val = x[block8_start + qubit]
            angle_block8 = self.scale * self.s_final * (feature_val + self.delta_final)
            # Apply rotations in the order: R_Y, then R_Z, then R_X
            qml.RY(phi=angle_block8, wires=qubit)
            qml.RZ(phi=angle_block8, wires=qubit)
            qml.RX(phi=angle_block8, wires=qubit)
