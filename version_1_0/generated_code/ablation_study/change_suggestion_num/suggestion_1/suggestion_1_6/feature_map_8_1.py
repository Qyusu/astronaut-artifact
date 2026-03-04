import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Layer-Scaled Butterfly Global CNOT with Final Heterogeneous Rotation (Block 8 Re-upload) Feature Map.

    This feature map divides the 80-dimensional PCA-reduced input into 8 layers (each with 10 features),
    which are sequentially encoded on a 10-qubit circuit. For each layer l (l = 1, ..., 8), the encoding
    applies three fixed rotations on each qubit in the order: R_Z, then R_X, then R_Y, with angles
    computed as:
        angle = π * s(l) * x[10*(l-1) + j]
    where s(l) is a fixed, non-trainable layer-specific scaling factor determined via PCA variance.

    After the rotations for each layer, local entanglement is introduced using adjacent CNOT gates.
    An optional three-qubit interaction layer (implemented via a Toffoli gate) is applied immediately
    afterwards to capture higher-order correlations.

    Once all layers have been processed, a butterfly global entanglement network is applied. This consists
    of two parts:
      1. Connecting the first half of the qubits with the corresponding qubits in the second half.
      2. Applying additional CNOT connections on fixed qubit pairs given by B = {(1,4), (2,5), (6,9), (7,10)}
         (converted to 0-indexed pairs: {(0,3), (1,4), (5,8), (6,9)}).

    Optionally, a fixed phase-shift layer (U_phase) is applied on all qubits with predetermined phases
    to enhance interference diversity. Finally, a re-upload stage (U_final) re-encodes the 8th block of
    features (x[70] to x[79]) using a different rotation order. In this final stage, the rotations are applied
    in the order R_Y, then R_Z, then R_X (which implements an effective operation R_X · R_Z · R_Y),
    with the angle computed as:
        angle = π * s_final * x[70+j]
    where s_final is a fixed scaling factor for the final re-upload stage.

    Note: Although the design is in principle independent of the number of qubits, this implementation
    is intended to be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, 
                 scaling_factors: list = None, s_final: float = 1.0,
                 use_interaction: bool = True, use_phase: bool = True, phase_shifts: list = None) -> None:
        """Initialize the Layer-Scaled Butterfly Global CNOT with Final Heterogeneous Rotation Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this design, typically n_qubits=10.
            n_layers (int, optional): Number of layers. Default is 8 (implying 80 input features).
            scale (float, optional): Base multiplier for rotation angles (typically π). Default is np.pi.
            scaling_factors (list, optional): List of layer-specific scaling factors s(l) for layers 1..n_layers.
                                              If None, defaults to [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5].
            s_final (float, optional): Fixed scaling factor for the final re-upload stage. Default is 1.0.
            use_interaction (bool, optional): Whether to include the three-qubit interaction layer (U_int). Default is True.
            use_phase (bool, optional): Whether to include the fixed phase-shift layer (U_phase). Default is True.
            phase_shifts (list, optional): List of predetermined phase shifts φ for each qubit in the phase layer.
                                           If None, defaults to [0.1, 0.2, ..., 1.0] (for n_qubits=10) or computed
                                           as 0.1*(j+1) for each qubit j.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.scale = scale
        self.s_final = s_final
        self.use_interaction = use_interaction
        self.use_phase = use_phase

        if scaling_factors is None:
            if n_layers != 8:
                # If n_layers is not 8, create a linear scaling factor between 0.8 and 0.8 + 0.1*(n_layers-1)
                self.scaling_factors = [0.8 + 0.1 * i for i in range(n_layers)]
            else:
                self.scaling_factors = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Length of scaling_factors ({len(scaling_factors)}) must equal n_layers ({n_layers}).")
            self.scaling_factors = scaling_factors

        if phase_shifts is None:
            self.phase_shifts = [0.1 * (j + 1) for j in range(n_qubits)]
        else:
            if len(phase_shifts) != n_qubits:
                raise ValueError(f"Length of phase_shifts ({len(phase_shifts)}) must equal n_qubits ({n_qubits}).")
            self.phase_shifts = phase_shifts

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layer-Scaled Butterfly Global CNOT with Final Heterogeneous Rotation Feature Map.
        
        The 80-dimensional input x is first partitioned into n_layers (default 8) blocks, each of size n_qubits (default 10).
        For each layer l (from 0 to n_layers-1), the following operations are applied on all qubits:
          1. Three rotations in the sequence R_Z, then R_X, then R_Y with
             angle = π * s(l) * x[layer*n_qubits + j] for each qubit j.
          2. Local entanglement via adjacent CNOT gates connecting qubits j and j+1 (for j=0 to n_qubits-2).
          3. Optionally, a fixed three-qubit interaction layer (implemented via a Toffoli gate on qubits [0, 1, 2]).
        
        After processing all layers, the circuit applies:
          4. A butterfly global entanglement network consisting of:
             a. CNOT gates connecting qubits from the first half to the corresponding qubits in the second half,
             b. For n_qubits==10, additional CNOT gates on fixed pairs: (0,3), (1,4), (5,8), (6,9) (0-indexed).
          5. Optionally, a fixed phase-shift layer applying predetermined phases φ on each qubit.
          6. Finally, a re-upload stage (U_final) that re-encodes the 8th block of features (x[70] to x[79]) using a different
             rotation order. Here the rotations are applied in the order R_Y, then R_Z, then R_X with angle = π * s_final * x[70+j].
             (This implements an effective operation R_X · R_Z · R_Y.)
        
        Args:
            x (np.ndarray): Input data array of shape (n_layers * n_qubits,). For default settings, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")
        
        # Process each layer sequentially
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            # Apply fixed rotations on each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_val = x[layer_start + qubit]
                angle = self.scale * self.scaling_factors[layer] * feature_val
                # Apply rotations in the order: R_Z, then R_X, then R_Y (effective operation: R_Y · R_X · R_Z)
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)
            
            # Local entanglement: apply adjacent CNOT gates (from qubit j to j+1)
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
            
            # Optional fixed three-qubit interaction layer (using a Toffoli gate on qubits [0, 1, 2])
            if self.use_interaction:
                qml.Toffoli(wires=[0, 1, 2])
        
        # Global butterfly entanglement network
        # Part 1: Connect first half to second half
        for i in range(self.n_qubits // 2):
            qml.CNOT(wires=[i, i + self.n_qubits // 2])
        
        # Part 2: Additional butterfly connections for 10-qubit architecture
        if self.n_qubits == 10:
            # Convert given 1-indexed pairs {(1,4), (2,5), (6,9), (7,10)} to 0-indexed: {(0,3), (1,4), (5,8), (6,9)}
            butterfly_pairs = [(0, 3), (1, 4), (5, 8), (6, 9)]
            for (p, q) in butterfly_pairs:
                qml.CNOT(wires=[p, q])
        
        # Optional fixed phase-shift layer on each qubit
        if self.use_phase:
            for qubit in range(self.n_qubits):
                qml.PhaseShift(phi=self.phase_shifts[qubit], wires=qubit)
        
        # Final re-upload stage using the 8th block of features (indices 70 to 79)
        # Re-encode with a different rotation order: desired effective operation is R_X · R_Z · R_Y,
        # so apply in circuit order: first R_Y, then R_Z, then R_X
        final_block_start = (self.n_layers - 1) * self.n_qubits
        for qubit in range(self.n_qubits):
            feature_val = x[final_block_start + qubit]
            angle = self.scale * self.s_final * feature_val
            qml.RY(phi=angle, wires=qubit)  # first gate
            qml.RZ(phi=angle, wires=qubit)  # second gate
            qml.RX(phi=angle, wires=qubit)  # final gate
