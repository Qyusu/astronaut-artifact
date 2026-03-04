import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingMultiRoundRingStarCycle(BaseFeatureMap):
    """Alternating Multi-Round Ring-Star Cycle feature map.

    This feature map implements a multi-round encoding strategy on a 10-qubit register.
    The 80-dimensional input (assumed to be pre-processed using PCA) is partitioned into 8 blocks of 10 features each.
    For each round, the features are grouped into blocks and each feature is encoded via an R_y rotation with an angle
    equal to 2π times its normalized value. After the rotations, an entanglement layer is applied. In even rounds
    (starting with the first round), a ring entanglement pattern (nearest-neighbor CZ gates in a cyclic topology)
    is used. In odd rounds, a star entanglement pattern is employed by selecting a hub qubit in a round-robin fashion
    and entangling it with all other qubits using CZ gates.

    The overall circuit is given by:
      |Φ(x)⟩ = [ ∏_{c=1}^{2} { U_{entanglement}^{(c)} ( ⨂_{l=0}^{7} [ ∏_{j=1}^{10} R_y(2π · x_{P^(c)(l,j)}) ] ) } ] |0⟩
    where the entanglement operator alternates between a ring and a star pattern in successive rounds.

    Note: While the design is agnostic to the number of qubits, this implementation is configured for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, n_rounds: int = 2) -> None:
        """Initialize the Alternating Multi-Round Ring-Star Cycle feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_layers (int, optional): Number of blocks (layers) to partition the input features. Default is 8.
                                       (n_qubits * n_layers should equal the total number of features, e.g., 80.)
            n_rounds (int, optional): Number of encoding rounds. Default is 2 (first round: ring, second round: star).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.n_rounds: int = n_rounds
        self.total_features: int = self.n_qubits * self.n_layers  # Expected to be 80 for default parameters

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Multi-Round Ring-Star Cycle feature map.

        The encoding is performed in multiple rounds. In each round:
          1. The input features are partitioned into blocks and each feature is encoded via an R_y rotation 
             with angle 2π * x_feature.
          2. Following the rotations, an entanglement layer is applied:
             - In rounds where round_index is even (0, 2, ...), a ring entanglement is applied using nearest-neighbor CZ gates.
             - In rounds where round_index is odd (1, 3, ...), a star entanglement is applied by selecting a hub qubit (round_index mod n_qubits)
               and entangling it with all other qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (total_features,). For default settings, this is (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        # Iterate through each round
        for round_index in range(self.n_rounds):
            # Encode the features block-wise
            for block in range(self.n_layers):
                for qubit in range(self.n_qubits):
                    # Mapping: P^(c)(l,j) = l * n_qubits + j
                    feature_index = block * self.n_qubits + qubit
                    angle = 2.0 * np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=qubit)

            # Apply the entanglement layer based on the current round
            if round_index % 2 == 0:
                # Even round: Apply ring entanglement (nearest-neighbor CZ gates in a cyclic pattern)
                for qubit in range(self.n_qubits - 1):
                    qml.CZ(wires=[qubit, qubit + 1])
                qml.CZ(wires=[self.n_qubits - 1, 0])
            else:
                # Odd round: Apply star entanglement
                # Select a hub qubit in a round-robin manner
                hub = round_index % self.n_qubits
                for qubit in range(self.n_qubits):
                    if qubit != hub:
                        qml.CZ(wires=[hub, qubit])
