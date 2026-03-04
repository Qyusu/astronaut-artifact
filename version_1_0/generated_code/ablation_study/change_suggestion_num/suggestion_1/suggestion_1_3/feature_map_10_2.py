import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual Alternating with Interleaved Star Entanglement Sublayer Feature Map.

    This feature map partitions an 80-dimensional normalized input into 10 segments (one per qubit, with 8 features each).
    It first applies a layer of RY rotations followed by RZ rotations (with angles scaled by π) on each qubit,
    thereby encoding the features strongly. A ring entanglement layer then creates local correlations by applying
    controlled-Z (CZ) gates between adjacent qubits in a cyclic configuration.
    Next, an interleaved star entanglement sublayer uses a designated hub qubit (qubit 0) that is entangled with all
    other qubits using CZ gates to promote global amplitude mixing. After this, the circuit applies a reversed
    second encoding layer where each qubit undergoes RZ rotations followed by RY rotations with a reduced scaling
    factor of 3π/4. Finally, a cross entanglement layer connects diametrically opposed qubits (pairs (0,5), (1,6),
    (2,7), (3,8), (4,9)) to further reinforce global correlations.

    Note:
        - The input vector x is expected to be of shape (80,), i.e. total features = n_qubits * features_per_qubit.
        - The cross entanglement layer requires an even number of qubits.
    """

    def __init__(self, n_qubits: int, first_scale: float = np.pi, second_scale: float = (3 * np.pi) / 4) -> None:
        """
        Initialize the Dual Alternating with Interleaved Star Entanglement Sublayer feature map.

        Args:
            n_qubits (int): Number of qubits to be used. For an 80-dimensional input, typically n_qubits=10.
            first_scale (float, optional): Scaling factor for the first encoding stage. Defaults to π.
            second_scale (float, optional): Scaling factor for the second encoding stage. Defaults to 3π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.first_scale: float = first_scale
        self.second_scale: float = second_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Dual Alternating with Interleaved Star Entanglement Sublayer feature map.

        The circuit is constructed as follows:

          1. First Encoding Layer:
             For each qubit, apply an RY rotation followed by an RZ rotation, each with angle = π * feature_value.
             The input vector is divided into segments based on the number of qubits.
          2. Ring Entanglement Layer:
             Apply CZ gates between adjacent qubits in a cyclic (ring) topology.
          3. Star Entanglement Sublayer:
             Designate qubit 0 as the hub and entangle it with every other qubit via CZ gates.
          4. Second Encoding Layer:
             For each qubit, apply an RZ rotation followed by an RY rotation, with angle = (3π/4) * feature_value.
          5. Cross Entanglement Layer:
             For an even number of qubits, connect diametrically opposed qubits (e.g., (0, n_qubits/2), (1, n_qubits/2+1), etc.) via CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,) with values in [0, 1].
        """
        total_features: int = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not divisible by the number of qubits {self.n_qubits}.")
        segment_length: int = total_features // self.n_qubits

        # --- First Encoding Layer ---
        # Encode each segment onto its corresponding qubit using RY followed by RZ rotations scaled by π
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                angle: float = self.first_scale * feature
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

        # --- Ring Entanglement Layer ---
        # Apply CZ gates between adjacent qubits in a cycle
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Star Entanglement Sublayer ---
        # Choose qubit 0 as the hub and entangle it with every other qubit
        for target in range(1, self.n_qubits):
            qml.CZ(wires=[0, target])

        # --- Second Encoding Layer ---
        # Re-encode each qubit using RZ followed by RY rotations scaled by 3π/4
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                angle: float = self.second_scale * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # --- Cross Entanglement Layer ---
        # Ensure the number of qubits is even for cross entanglement
        if self.n_qubits % 2 != 0:
            raise ValueError("Cross entanglement layer requires an even number of qubits.")
        half: int = self.n_qubits // 2
        # Connect diametrically opposed qubits: (0, half), (1, half+1), ..., (half-1, n_qubits-1)
        for qubit in range(half):
            qml.CZ(wires=[qubit, qubit + half])
