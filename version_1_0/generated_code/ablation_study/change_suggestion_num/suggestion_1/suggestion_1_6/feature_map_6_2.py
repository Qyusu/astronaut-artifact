import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Layer-Scaled Ring Global CPHASE Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input into 8 layers, each with 10 features.
    For each layer l, every qubit is encoded with a fixed sequence of rotations applied in the order
    R_Z, R_X, and then R_Y. The rotation angles are computed as:
         angle = π * s(l) * feature_value,
    where s(l) is a fixed, layer-specific scaling factor.

    Within each layer, local entanglement is applied using a chain of adjacent CPHASE (ControlledPhaseShift)
    gates connecting qubits in a linear fashion. After processing all layers, a global ring entanglement is
    applied to all qubits by connecting each qubit to its neighbor in a cyclic pattern. This helps to
    coherently mix information across layers while keeping the encoding linear and using non-trainable
    parameters.

    Note: Although this design is presented in a manner that does not depend on the number of qubits,
    the implementation will be executed on a 10-qubit simulator in practice.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, 
                 scaling_factors: list = None, local_phase: float = np.pi/4, global_phase: float = np.pi/4) -> None:
        """Initialize the Layer-Scaled Ring Global CPHASE Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this design, typically n_qubits should be 10.
            n_layers (int, optional): Number of sequential layers. Default is 8 (thus 80 features in total).
            scale (float, optional): Base scale factor for computing rotation angles. Default is π.
            scaling_factors (list, optional): List of layer-specific scaling factors s(l). If None, defaults to
                                              [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5].
            local_phase (float, optional): Fixed phase angle for local CPHASE gates. Default is π/4.
            global_phase (float, optional): Fixed phase angle for global ring CPHASE gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale
        
        if scaling_factors is None:
            # Default scaling factors for 8 layers
            self.scaling_factors = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Length of scaling_factors ({len(scaling_factors)}) must equal n_layers ({n_layers}).")
            self.scaling_factors = scaling_factors
        
        self.local_phase: float = local_phase
        self.global_phase: float = global_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Layer-Scaled Ring Global CPHASE Feature Map.
        
        The 80-dimensional input x (for 8 layers and 10 qubits per layer) is partitioned into 8 sequential
        layers. For each layer:
          1. Each qubit j (0-indexed) is encoded using rotations R_Z, then R_X, and finally R_Y with
             rotation angles computed as: angle = scale * s(l) * x[layer*n_qubits + j].
          2. Local entanglement is applied using a chain of adjacent CPHASE (ControlledPhaseShift)
             gates between qubits j and j+1 (for j=0,...,8).
        After processing all layers, a global ring entanglement is applied:
          - For each qubit j, a CPHASE gate is applied between qubit j and its neighbor (j+1 modulo n_qubits).
        
        Args:
            x (np.ndarray): Input data of shape (n_layers * n_qubits,). For n_qubits=10 and n_layers=8, 80 features are expected.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")
        
        # Process each layer sequentially
        for layer in range(self.n_layers):
            layer_start = layer * self.n_qubits
            # Apply the sequence of rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_val = x[layer_start + qubit]
                # Compute the rotation angle using the fixed scaling factor for this layer
                angle = self.scale * self.scaling_factors[layer] * feature_val
                # Apply rotations in order: R_Z, then R_X, then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)

            # Apply local entanglement within the layer using adjacent CPHASE gates
            for j in range(self.n_qubits - 1):
                qml.ControlledPhaseShift(phi=self.local_phase, wires=[j, j + 1])
        
        # After processing all layers, apply global ring entanglement
        # Connect each qubit to its neighbor in a cyclic (ring) pattern
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.global_phase, wires=[j, next_qubit])
