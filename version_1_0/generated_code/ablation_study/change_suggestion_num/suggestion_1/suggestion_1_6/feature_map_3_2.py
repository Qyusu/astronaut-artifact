import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Global Entangled Triple Rotation with CPHASE feature map.

    This feature map divides an 80-dimensional normalized input into 8 layers (for a 10-qubit device,
    each layer has 10 features). For each layer, a unique fixed permutation rearranges the 10 features
    before encoding. Then, each permuted feature is encoded on a qubit via three sequential rotations
    applied in the order R_Z, R_X, and R_Y; each rotation angle is computed as (scale * feature_value),
    where the default scale is π. Within the layer, qubits are entangled in a circular (ring) structure using
    ControlledPhaseShift (CPHASE) gates connecting each qubit to its right neighbor (with the last qubit
    connected to the first).

    After processing all layers, a global entanglement layer is applied using an all-to-all network of
    CPHASE gates connecting every pair of qubits, which enhances correlations across layers.

    This quantum circuit encodes classical data in a non-trainable, linear manner with dual-level entanglement,
    designed to robustly blend intra- and inter-layer information.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, scale: float = np.pi, cp_angle: float = np.pi) -> None:
        """Initialize the Permutation-Enhanced Global Entangled Triple Rotation with CPHASE feature map.

        Args:
            n_qubits (int): Number of qubits. For a 10-qubit simulator, this should be 10.
            n_layers (int, optional): Number of layers (groups of features). Default is 8.
            scale (float, optional): Scale factor for rotation angles (angle = scale * feature_value). Default is π.
            cp_angle (float, optional): Fixed phase angle used in ControlledPhaseShift operations. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scale: float = scale
        self.cp_angle: float = cp_angle

        # Generate unique fixed permutations for each layer using cyclic shifts.
        # For layer l, the permutation is a cyclic shift of the indices [0, 1, ..., n_qubits-1] by l positions.
        self.permutations = [np.roll(np.arange(n_qubits), shift=l) for l in range(n_layers)]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation-Enhanced Global Entangled Triple Rotation with CPHASE feature map.

        The 80-dimensional input x is divided into n_layers groups (each of size n_qubits). For each layer, a unique fixed
        permutation is applied to the 10 features before they are encoded onto the qubits via three sequential rotations
        (R_Z, R_X, and R_Y) with angles (scale * feature_value). A local entanglement is then performed within the layer
        in a ring (circular) structure using ControlledPhaseShift (CPHASE) gates. Finally, a global entanglement step
        applies an all-to-all network of CPHASE gates among all qubits.

        Args:
            x (np.ndarray): Input data with shape (n_layers * n_qubits,). For a 10-qubit device and 8 layers, x should have 80 features.
        """
        expected_length = self.n_layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input dimension mismatch: expected {expected_length} features, got {len(x)}")

        # Process each layer
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            # Extract features for the current layer
            layer_features = x[start_idx:end_idx]
            # Apply the fixed permutation for this layer
            permutation = self.permutations[layer]
            permuted_features = layer_features[permutation]

            # Encode each permuted feature onto its corresponding qubit using three sequential rotations
            for qubit in range(self.n_qubits):
                angle = self.scale * permuted_features[qubit]
                # Apply rotations: R_Z, then R_X, then R_Y
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)

            # Local entanglement within the layer using a circular (ring) structure of CPHASE gates
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits  # circularly connect last qubit to first
                qml.ControlledPhaseShift(phi=self.cp_angle, wires=[qubit, target])

        # Final global entanglement: all-to-all network of CPHASE gates among all qubits
        for i in range(self.n_qubits - 1):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_angle, wires=[i, j])
