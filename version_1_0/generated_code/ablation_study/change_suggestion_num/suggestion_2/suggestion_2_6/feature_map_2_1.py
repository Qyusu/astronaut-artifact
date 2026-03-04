import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Sequential and Global Entanglement Feature Map.

    This feature map encodes an 80-dimensional classical input (divided into 8 groups, each of size
    n_qubits) into a quantum circuit acting on n_qubits. For each of the 8 local layers, rotations
    RZ and RX are applied with angles computed as π multiplied by a scaling factor and the corresponding
    feature value. After each of the two sequential local layers, a local entanglement pattern (via CNOT
    gates with an alternating pattern) is applied. After every two layers (i.e. one block), a global
    entanglement stage is introduced by applying an all-to-all CNOT connectivity to capture long-range
    correlations.
    
    The design is independent of the number of qubits, but in our use case it is executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, scaling_factors: list[float] = None) -> None:
        """Initialize the Seed feature map class.
        
        Args:
            n_qubits (int): Number of qubits.
            scaling_factors (list[float], optional): A list of 8 scaling factors, one per local rotation layer.
                Defaults to a vector of ones (i.e. no additional scaling).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Default scaling factors: one for each of the 8 local rotation layers
        if scaling_factors is None:
            scaling_factors = np.ones(8)
        else:
            if len(scaling_factors) != 8:
                raise ValueError("Scaling factors must be a list or array of length 8.")
            scaling_factors = np.array(scaling_factors)

        self.scaling_factors: np.ndarray = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Hybrid Sequential and Global Entanglement Feature Map.

        The input x is assumed to be an 80-dimensional vector (for 10 qubits, 8 groups of 10 features).
        For each of the 8 local layers, the circuit applies rotations and local entanglement patterns,
        followed by a global entanglement stage after every two layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input length must be {expected_features} but got {x.shape[0]}")

        num_blocks = 4  # 8 layers divided into 4 blocks

        # Loop over each block
        for block in range(num_blocks):
            # First local rotation layer of the block (layer index: 2*block)
            layer_idx = 2 * block
            group_start = layer_idx * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = np.pi * self.scaling_factors[layer_idx] * x[group_start + qubit]
                # Apply rotations: first RZ then RX
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            # Apply local entanglement pattern for the first layer
            self._apply_local_entanglement(layer_idx)

            # Second local rotation layer of the block (layer index: 2*block + 1)
            layer_idx = 2 * block + 1
            group_start = layer_idx * self.n_qubits
            for qubit in range(self.n_qubits):
                angle = np.pi * self.scaling_factors[layer_idx] * x[group_start + qubit]
                # Apply rotations: first RZ then RX
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            # Apply local entanglement pattern for the second layer
            self._apply_local_entanglement(layer_idx)

            # Apply global entanglement stage to capture long-range correlations
            self._apply_global_entanglement()

    def _apply_local_entanglement(self, layer_index: int) -> None:
        """Apply a local entanglement pattern using CNOT gates.

        The entanglement pattern alternates based on the parity of the layer index:
          - For even layer indices, CNOT gates are applied between pairs (0,1), (2,3), ...
          - For odd layer indices, CNOT gates are applied between pairs (1,2), (3,4), ...

        Args:
            layer_index (int): Index of the current local layer.
        """
        if layer_index % 2 == 0:
            # Even layer: entangle pairs starting from qubit 0
            for i in range(0, self.n_qubits - 1, 2):
                qml.CNOT(wires=[i, i + 1])
        else:
            # Odd layer: entangle pairs starting from qubit 1
            for i in range(1, self.n_qubits - 1, 2):
                qml.CNOT(wires=[i, i + 1])

    def _apply_global_entanglement(self) -> None:
        """Apply a global entanglement operation connecting all qubit pairs using CNOT gates.

        This approximates an all-to-all entanglement configuration, enabling the circuit to capture
        long-range correlations among qubits.
        """
        for j in range(self.n_qubits):
            for k in range(j + 1, self.n_qubits):
                qml.CNOT(wires=[j, k])
