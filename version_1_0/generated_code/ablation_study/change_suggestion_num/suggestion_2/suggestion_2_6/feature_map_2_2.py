import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """Circular PCA-Weighted Entanglement Feature Map.

    This feature map encodes an 80-dimensional classical input, assumed to be organized into 8 sequential groups
    (each of size n_qubits), into a quantum circuit. In each layer, each qubit undergoes RZ and RX rotations
    with angles determined by π multiplied by a layer-specific PCA-derived scaling factor and the corresponding
    input feature value. A local circular entanglement pattern is induced via a ring of ControlledPhaseShift (CPHASE)
    gates connecting each qubit to its neighbor (cyclically). Furthermore, after every two layers, a global entanglement
    stage is applied using an all-to-all CPHASE gate configuration to infuse long-range correlations into the state.

    Note:
      - The structure relies on 8 layers (thus expecting an input size of 8 * n_qubits) and is designed to run on a
        10-qubit simulator (i.e. n_qubits = 10), though the implementation is independent of the qubit count.
    """

    def __init__(self, n_qubits: int, scaling_factors: list[float] = None, 
                 local_ent_angle: float = np.pi/4, global_ent_angle: float = np.pi/8) -> None:
        """Initialize the Circular PCA-Weighted Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-d feature input).
            scaling_factors (list[float], optional): A list of 8 layer-specific scaling factors.
                Defaults to ones if not provided.
            local_ent_angle (float, optional): The phase angle for local circular entanglement (CPHASE gate).
                Default is π/4.
            global_ent_angle (float, optional): The phase angle for global entanglement (all-to-all CPHASE gates).
                Default is π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # The input must be divided into 8 groups, each of size n_qubits
        if scaling_factors is None:
            scaling_factors = np.ones(8)
        else:
            if len(scaling_factors) != 8:
                raise ValueError("Scaling factors must be a list or array of length 8.")
            scaling_factors = np.array(scaling_factors)
        self.scaling_factors: np.ndarray = scaling_factors

        self.local_ent_angle: float = local_ent_angle
        self.global_ent_angle: float = global_ent_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Circular PCA-Weighted Entanglement Feature Map.

        The 80-dimensional input vector x is divided into 8 groups (each with n_qubits features).
        For each layer, sequential RZ and RX rotations are applied to all qubits with rotation angles
        given by π * (layer-specific scaling factor) * (feature value). After each layer, a circular
        entanglement pattern using CPHASE gates (U_alt) is applied. Furthermore, after every two layers,
        a full global entanglement stage (U_global) employing an all-to-all CPHASE gate configuration is introduced.

        Args:
            x (np.ndarray): Input data with shape (8 * n_qubits, ).
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input length must be {expected_features} but got {x.shape[0]}")

        num_blocks = 4  # There are 8 layers divided into 4 blocks

        for block in range(num_blocks):
            # First layer in the block (layer index: 2*block)
            layer_index = 2 * block
            group_start = layer_index * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = np.pi * self.scaling_factors[layer_index] * x[group_start + qubit]
                # Apply RZ rotation followed by RX rotation on each qubit
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            # Apply local circular entanglement pattern (U_alt) using CPHASE gates in a ring
            self._apply_circular_entanglement()

            # Second layer in the block (layer index: 2*block + 1)
            layer_index = 2 * block + 1
            group_start = layer_index * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = np.pi * self.scaling_factors[layer_index] * x[group_start + qubit]
                # Apply RZ rotation followed by RX rotation on each qubit
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            # Apply local circular entanglement pattern (U_alt) again
            self._apply_circular_entanglement()

            # After every two layers, apply a global entanglement stage (U_global) using all-to-all CPHASE gates
            self._apply_global_entanglement()

    def _apply_circular_entanglement(self) -> None:
        """Apply a circular entanglement pattern using CPHASE gates in a ring configuration.

        For each qubit j, a ControlledPhaseShift gate is applied between qubit j and its neighbor
        (with the last qubit connected back to the first to form a ring).
        """
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.local_ent_angle, wires=[qubit, next_qubit])

    def _apply_global_entanglement(self) -> None:
        """Apply a global entanglement stage using all-to-all CPHASE gate connections.

        This operation applies a ControlledPhaseShift gate between every unique pair of qubits,
        thereby enabling full connectivity and capturing long-range feature correlations.
        """
        for j in range(self.n_qubits):
            for k in range(j + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_ent_angle, wires=[j, k])
