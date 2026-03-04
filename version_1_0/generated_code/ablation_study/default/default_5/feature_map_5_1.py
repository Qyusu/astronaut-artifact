import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedAlternatingEntanglementMap(BaseFeatureMap):
    """Optimized Alternating Entanglement Map feature map.

    This feature map divides the normalized 80-dimensional PCA MNIST data into 8 sequential groups, each mapped to a layer
    on a 10-qubit device. In each layer, every qubit undergoes an RY rotation with an angle of 0.9π times its
    corresponding feature, followed by an RZ rotation with an angle of 0.6π times the same feature. After these
    rotations, a local cyclic entanglement is established using controlled-Z (CZ) gates between adjacent qubits in a
    ring topology.

    Furthermore, an alternating cross-layer entanglement strategy is implemented:
      - In even-indexed layers, qubits 0–4 are paired with qubits 5–9 respectively.
      - In odd-indexed layers, a shifted pairing is used: pairs (0,6), (1,7), (2,8), (3,9), (4,5).

    Finally, a moderated global entanglement layer is applied via selective controlled-phase (CP) gates between qubits
    i and i+5 (for i = 0,…,4) to consolidate higher-order correlations.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Optimized Alternating Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers. Each layer corresponds to a group of 10 features (total features = layers * 10).
                                    Defaults to 8.
            ry_multiplier (float, optional): Multiplier for the RY rotation angle. Defaults to 0.9π.
            rz_multiplier (float, optional): Multiplier for the RZ rotation angle. Defaults to 0.6π.
            cp_phase (float, optional): Phase angle for the controlled-phase (CP) gates in the global entanglement layer.
                                        Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.ry_multiplier = ry_multiplier if ry_multiplier is not None else 0.9 * np.pi
        self.rz_multiplier = rz_multiplier if rz_multiplier is not None else 0.6 * np.pi
        self.cp_phase = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Alternating Entanglement Map.

        The input x is expected to be a one-dimensional NumPy array of length (layers * n_qubits), typically 80.
        For each layer l (0 ≤ l ≤ 7):
          - For each qubit i (0 ≤ i ≤ 9):
                * Apply an RY rotation with angle = 0.9π * x[10*l + i].
                * Apply an RZ rotation with angle = 0.6π * x[10*l + i].
          - Apply cyclic entanglement: connect each qubit to its neighbor in a ring topology using CZ gates.
          - Apply alternating cross-layer entanglement:
                * Even layers: pair qubits (0,5), (1,6), (2,7), (3,8), (4,9).
                * Odd layers: pair qubits (0,6), (1,7), (2,8), (3,9), (4,5).
        After processing all layers, apply a final global entanglement layer with CP gates between complementary qubits
        (i and i+5 for i = 0,…,4).

        Args:
            x (np.ndarray): Input feature vector of length (layers * n_qubits) (typically 80).
        """
        expected_length = self.layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")

        # Process each layer
        for l in range(self.layers):
            # Apply local rotations for each qubit in layer l
            for qubit in range(self.n_qubits):
                feature_index = l * self.n_qubits + qubit
                feature_value = x[feature_index]
                # RY rotation with angle = 0.9π * feature_value
                qml.RY(phi=self.ry_multiplier * feature_value, wires=[qubit])
                # RZ rotation with angle = 0.6π * feature_value
                qml.RZ(phi=self.rz_multiplier * feature_value, wires=[qubit])

            # Apply cyclic entanglement: connect each qubit to its neighbor in a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # Apply alternating cross-layer entanglement
            if l % 2 == 0:
                # Even-indexed layer: standard pairing (0,5), (1,6), (2,7), (3,8), (4,9)
                for i in range(self.n_qubits // 2):
                    qml.CZ(wires=[i, i + self.n_qubits // 2])
            else:
                # Odd-indexed layer: shifted pairing (0,6), (1,7), (2,8), (3,9), (4,5)
                shifted_pairs = [(0, 6), (1, 7), (2, 8), (3, 9), (4, 5)]
                for q1, q2 in shifted_pairs:
                    qml.CZ(wires=[q1, q2])

        # Apply final global entanglement: CP gates between complementary qubits (0,5), (1,6), (2,7), (3,8), (4,9)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])
