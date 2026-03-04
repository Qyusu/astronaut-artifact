import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridRotationWithTripleOffsetEntanglement(BaseFeatureMap):
    """
    Hybrid Rotation with Triple Offset Entanglement Feature Map.

    This feature map encodes an 80-dimensional input into a quantum state via layered encoding and a sequence
    of entangling operations. The input is divided into 8 layers using a round-robin assignment such that for
    each layer l (l = 0,...,7), the j-th qubit receives the feature x[8*j + l]. Each layer applies rotations with
    angles given by s_l * π * x, where s_l is a fixed scaling factor for that layer. The rotation ordering
    is hybrid: even-numbered layers apply R_Z followed by R_X, while odd-numbered layers apply R_X followed
    by R_Z. 

    After the rotations, a four-stage entanglement sequence is executed in the following order:
      1. Circular entanglement: nearest-neighbor CNOTs (qubit j to qubit (j+1) mod n_qubits).
      2. Star-pattern entanglement: CNOTs from a designated hub (default qubit 0) to all other qubits.
      3. Offset entanglement (offset 5): CNOT from each qubit j to qubit (j+5) mod n_qubits.
      4. Offset entanglement (offset 3): CNOT from each qubit j to qubit (j+3) mod n_qubits.

    This design aims to achieve a robust encoding with enhanced local and global correlations, helping improve QSVM
    classification performance and resilience to noise on NISQ devices.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, scaling_factors: list = None) -> None:
        """
        Initialize the Hybrid Rotation with Triple Offset Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit (expected to be 10).
            n_layers (int, optional): Number of layers for encoding. Default is 8.
            hub (int, optional): The hub qubit for the star-pattern entanglement. Default is 0.
            scaling_factors (list, optional): List of scaling factors for each layer (length must be n_layers).
                                              Each rotation angle is computed as s * π * x. If None, defaults to [1.0]*n_layers.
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
        Create the quantum circuit for the Hybrid Rotation with Triple Offset Entanglement feature map.

        The 80-dimensional input is partitioned into n_layers layers using a round-robin scheme such that for
        each layer l (0 ≤ l < n_layers) and qubit j (0 ≤ j < n_qubits), the feature x[8*j + l] is used for encoding.

        For even layers (l even):
            Apply R_Z(s_l * π * x) followed by R_X(s_l * π * x) on each qubit.
        For odd layers (l odd):
            Apply R_X(s_l * π * x) followed by R_Z(s_l * π * x) on each qubit.

        Following the rotations, the circuit executes the following entanglement stages in order:
            1. Circular entanglement: CNOT from qubit j to qubit (j+1) mod n_qubits.
            2. Star-pattern entanglement: CNOT from the hub qubit to all other qubits.
            3. Offset entanglement (offset 5): CNOT from qubit j to qubit (j+5) mod n_qubits.
            4. Offset entanglement (offset 3): CNOT from qubit j to qubit (j+3) mod n_qubits.

        Args:
            x (np.ndarray): Input data vector with shape (n_qubits * n_layers,), e.g., 80 for 10 qubits and 8 layers.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected {expected_dim}.")

        # Loop over each layer
        for l in range(self.n_layers):
            # For each qubit, assign the corresponding feature and apply rotations
            for j in range(self.n_qubits):
                # Compute the index using round-robin assignment: feature index = 8 * j + l
                feature_index = j * self.n_layers + l
                angle = self.scaling_factors[l] * np.pi * x[feature_index]

                # Apply hybrid rotation ordering based on layer parity
                if l % 2 == 0:
                    # Even layer: R_Z then R_X
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])
                else:
                    # Odd layer: R_X then R_Z
                    qml.RX(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])

            # Four-stage entanglement sequence
            # 1. Circular entanglement: nearest-neighbor CNOTs
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # 2. Star-pattern entanglement: hub qubit to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # 3. Offset entanglement with offset 5: CNOT from qubit j to (j+5) mod n_qubits
            for j in range(self.n_qubits):
                target = (j + 5) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # 4. Offset entanglement with offset 3: CNOT from qubit j to (j+3) mod n_qubits
            for j in range(self.n_qubits):
                target = (j + 3) % self.n_qubits
                qml.CNOT(wires=[j, target])
