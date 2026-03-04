import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ScaledDualStageEntangledFeatureMapWithOffsetCrossLinks(BaseFeatureMap):
    """Scaled Dual-Stage Entangled Feature Map with Offset Cross-Links.

    This feature map encodes an 80-dimensional input into a quantum state via layered data encoding.
    The 80-dimensional input is divided into 8 layers using a round-robin assignment so that layer l encodes
    the feature x_{8*j+l} on qubit j. Each rotation gate (R_Z and R_X) is scaled by a predetermined factor s_l,
    resulting in rotation angles of s_l * π * x. The rotations are applied in a consistent order: R_Z followed by R_X.
    After the rotations, the circuit applies a dual-stage entanglement sequence comprising:
      1. Circular entanglement with nearest-neighbor CNOT gates (CNOT from qubit j to qubit (j+1) mod n_qubits),
      2. Star-pattern entanglement using a hub (qubit 0) to entangle with all other qubits,
    followed by an additional offset entanglement stage that cross-links qubits by connecting each qubit j with qubit
    (j+5) mod n_qubits. This design aims to enhance both local and global correlations, which can help mitigate
    noise effects on NISQ devices.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, scaling_factors: list = None) -> None:
        """
        Initialize the Scaled Dual-Stage Entangled Feature Map with Offset Cross-Links.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit.
            n_layers (int, optional): Number of layers for data encoding. Default is 8.
            hub (int, optional): The hub qubit used in the star-pattern entangler. Default is 0.
            scaling_factors (list, optional): A list of scaling factors s_l (one per layer) that scale the rotation angles.
                                              Each rotation angle is computed as s_l * π * x. If None, defaults to a list of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.hub = hub
        if scaling_factors is None:
            self.scaling_factors = [1.0 for _ in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Expected scaling_factors of length {n_layers}, but got {len(scaling_factors)}")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Scaled Dual-Stage Entangled Feature Map with Offset Cross-Links.

        The input vector x should have a dimensionality of (n_qubits * n_layers), e.g., 80 for 10 qubits and 8 layers.
        For each layer l (0 ≤ l < n_layers), each qubit j encodes the feature x_{8*j+l} using rotations:
            R_Z(angle) followed by R_X(angle),
        where angle = s_l * π * x_{8*j+l} and s_l is the predetermined scaling factor for that layer.
        After the rotations, the circuit applies the following entangling operations in order:
            1. Circular entangler: CNOT from each qubit j to qubit (j+1) mod n_qubits.
            2. Star-pattern entangler: CNOT from the hub qubit (default 0) to every other qubit.
            3. Offset entangler: CNOT from each qubit j to qubit (j+5) mod n_qubits.

        Args:
            x (np.ndarray): Input data vector with shape (n_qubits * n_layers,).
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match expected {expected_dim}.")

        # Iterate over each layer
        for l in range(self.n_layers):
            # Apply the rotation gates on each qubit in layer l
            for j in range(self.n_qubits):
                feature_index = j * self.n_layers + l  # feature x_{8*j + l}
                angle = self.scaling_factors[l] * np.pi * x[feature_index]
                # Apply rotations in the consistent order: R_Z followed by R_X
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])

            # Apply circular entanglement: CNOT between each qubit and its neighbor
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Apply star-pattern entanglement: qubit 'hub' (default 0) to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # Apply offset entanglement: connect each qubit j with qubit (j+5) mod n_qubits
            for j in range(self.n_qubits):
                target = (j + 5) % self.n_qubits
                qml.CNOT(wires=[j, target])
