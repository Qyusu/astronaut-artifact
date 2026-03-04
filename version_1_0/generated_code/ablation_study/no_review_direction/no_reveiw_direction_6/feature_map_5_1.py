import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class NonuniformHybridRotationWithTripleOffsetEntanglement(BaseFeatureMap):
    """
    Nonuniform Hybrid Rotation with Triple Offset Entanglement Feature Map.

    This feature map partitions the 80-dimensional input into 8 layers via a round-robin permutation, so that for each layer l (l = 0,...,7) and for each qubit j (j = 0,...,9),
    the feature x[8*j + l] is used. Each layer is assigned a predetermined scaling factor sₗ, and the rotation gates are applied following a
    nonuniform, layer-dependent schedule:
      - For layers {0, 3, 5}: apply a R_Z rotation followed by a R_X rotation.
      - For layers {1, 2, 4, 6, 7}: apply a R_X rotation followed by a R_Z rotation.
    The rotation angle for qubit j in layer l is computed as (sₗ * π * x[8*j+l]).

    After encoding the input via these rotations, the circuit enforces a five-stage entanglement structure to capture both local and global
    qubit correlations. The entanglement stages are applied sequentially in each layer as follows:
      1. Circular entanglement: CNOT between each qubit j and its neighbor (j+1 mod n_qubits).
      2. Star-pattern entanglement: CNOT from a hub qubit (default 0) to every other qubit.
      3. Offset entanglement with offset 5: CNOT from qubit j to qubit (j+5 mod n_qubits).
      4. Offset entanglement with offset 3: CNOT from qubit j to qubit (j+3 mod n_qubits).
      5. Offset entanglement with offset 7: CNOT from qubit j to qubit (j+7 mod n_qubits).

    This design leverages fixed, non-trainable rotations and a robust entanglement scheme to enhance kernel expressivity while avoiding issues like barren plateaus.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, scaling_factors: list = None) -> None:
        """
        Initialize the Nonuniform Hybrid Rotation with Triple Offset Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit (e.g., 10).
            n_layers (int, optional): Number of layers to partition the input. Default is 8.
            hub (int, optional): The hub qubit for the star-pattern entanglement. Default is 0.
            scaling_factors (list, optional): A list of scaling factors [s₀, s₁, ..., s₇] for each layer. Each rotation angle is computed as sₗ * π * x.
                                              If None, defaults to [1.0] * n_layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        if scaling_factors is None:
            self.scaling_factors = [1.0 for _ in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Expected scaling_factors of length {n_layers}, but got {len(scaling_factors)}")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Nonuniform Hybrid Rotation with Triple Offset Entanglement feature map.

        The 80-dimensional input is partitioned into n_layers layers using a round-robin assignment such that for each layer l (0 ≤ l < n_layers)
        and qubit j (0 ≤ j < n_qubits), the feature x[8*j+l] is used for encoding. The rotation angle for qubit j at layer l is given by
        sₗ * π * x[8*j+l], with sₗ being the layer-specific scaling factor.

        Rotation schedule per layer:
            - For layers {0, 3, 5}: apply R_Z then R_X rotations.
            - For layers {1, 2, 4, 6, 7}: apply R_X then R_Z rotations.

        Entanglement sequence applied for each layer:
            1. Circular entanglement: CNOT from qubit j to (j+1) mod n_qubits.
            2. Star-pattern entanglement: CNOT from the hub qubit to every other qubit.
            3. Offset entanglement with offset 5: CNOT from qubit j to (j+5) mod n_qubits.
            4. Offset entanglement with offset 3: CNOT from qubit j to (j+3) mod n_qubits.
            5. Offset entanglement with offset 7: CNOT from qubit j to (j+7) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (n_qubits * n_layers,), e.g., 80 for 10 qubits and 8 layers.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected {expected_dim}.")

        # Define layer groups for rotation ordering
        # For layers 0, 3, and 5, apply R_Z then R_X
        group_rz_then_rx = {0, 3, 5}
        # For layers 1, 2, 4, 6, and 7, apply R_X then R_Z
        group_rx_then_rz = {1, 2, 4, 6, 7}

        # Loop over each layer
        for l in range(self.n_layers):
            # Apply the layer-specific rotations to each qubit
            for j in range(self.n_qubits):
                feature_index = j * self.n_layers + l  # round-robin index: x_{8*j+l}
                angle = self.scaling_factors[l] * np.pi * x[feature_index]

                if l in group_rz_then_rx:
                    # For layers 0,3,5: R_Z followed by R_X
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])
                elif l in group_rx_then_rz:
                    # For layers 1,2,4,6,7: R_X followed by R_Z
                    qml.RX(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
                else:
                    # Fallback (should not occur for l in 0..7)
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])

            # Entanglement Stage 1: Circular entanglement (nearest-neighbor interactions)
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Entanglement Stage 2: Star-pattern entanglement (hub-based)
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # Entanglement Stage 3: Offset entanglement with offset 5
            for j in range(self.n_qubits):
                target = (j + 5) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Entanglement Stage 4: Offset entanglement with offset 3
            for j in range(self.n_qubits):
                target = (j + 3) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Entanglement Stage 5: Offset entanglement with offset 7
            for j in range(self.n_qubits):
                target = (j + 7) % self.n_qubits
                qml.CNOT(wires=[j, target])
