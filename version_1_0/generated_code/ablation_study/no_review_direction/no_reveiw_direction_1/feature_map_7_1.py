import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveStatisticalPrimeOffsetHybridLadderZigzagEntanglementFeatureMapV7(BaseFeatureMap):
    """Adaptive Statistical Prime Offset with Hybrid Ladder-Zigzag Entanglement Feature Map v7.

    This feature map partitions an 80-dimensional input vector into 8 layers (each with 10 features). For each layer l,
    an offline measure of average variance v_l is computed on the block of 10 features, and a mapping function f assigns
    a prime offset δ_l from the set {2, 3, 5, 7, 11} based on v_l. This adaptive offset shifts the features to create overlapping
    encodings. In each layer, every qubit (total n_qubits, executed on a 10-qubit simulator) undergoes three sequential
    rotations with angles given by λ·2π·x, where the rotation order is cyclically rotated:
        l mod 3 = 1: (RZ, RX, RY)
        l mod 3 = 2: (RX, RY, RZ)
        l mod 3 = 0: (RY, RZ, RX)
    The entanglement topology also varies with the layer:
        l mod 3 = 1: ring entangler
        l mod 3 = 2: hybrid entangler (ladder followed by zigzag)
        l mod 3 = 0: pure ladder entangler
    The overall unitary U(x) is the product of these layer unitaries, and the QSVM kernel is computed as the squared
    inner product between these states.
    """
    def __init__(
        self,
        n_qubits: int,
        reps: int = 8,
        lambda_scaling: float = 1.0,
        V_min: float = 0.0,
        V_max: float = 0.25
    ) -> None:
        """Initialize the Adaptive Statistical Prime Offset with Hybrid Ladder-Zigzag Entanglement Feature Map v7.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
            V_min (float, optional): Minimum variance expected for a layer. Defaults to 0.0.
            V_max (float, optional): Maximum variance expected for a layer. Defaults to 0.25.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.V_min: float = V_min
        self.V_max: float = V_max
        
    def _get_prime_offset(self, variance: float) -> int:
        """Map the variance value to a prime offset from the set {2, 3, 5, 7, 11}.

        The mapping is done by partitioning the interval [V_min, V_max] into 5 equal segments.

        Args:
            variance (float): The computed variance for the current layer.

        Returns:
            int: The prime offset δ_l.
        """
        interval = (self.V_max - self.V_min) / 5
        if variance < self.V_min + interval:
            return 2
        elif variance < self.V_min + 2 * interval:
            return 3
        elif variance < self.V_min + 3 * interval:
            return 5
        elif variance < self.V_min + 4 * interval:
            return 7
        else:
            return 11
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Adaptive Statistical Prime Offset with Hybrid Ladder-Zigzag Entanglement Feature Map v7 circuit.

        The 80-dimensional input vector x is partitioned into 8 layers of 10 features.
        For each layer l (1-indexed):
          1. Compute the variance v_l of the 10-feature block.
          2. Determine the prime offset δ_l = f(v_l) from {2, 3, 5, 7, 11}.
          3. For every qubit q in the layer, compute the rotation angle as:
                angle = lambda_scaling * 2π * x[ ((l-1)*n_qubits + q + δ_l) mod 80 ]
          4. Apply three rotations in a cyclic order dependent on l mod 3:
                - l mod 3 == 1: (RZ, RX, RY)
                - l mod 3 == 2: (RX, RY, RZ)
                - l mod 3 == 0: (RY, RZ, RX)
          5. Apply an entanglement operator U_E^(l) as:
                - l mod 3 == 1: ring entangler
                - l mod 3 == 2: hybrid entangler (ladder entangler followed by zigzag entangler)
                - l mod 3 == 0: ladder entangler

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.reps  # Expected to be 80
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Process each layer
        for layer in range(self.reps):
            layer_index = layer + 1  # Use 1-indexing for decision rules
            # Extract the block corresponding to the current layer
            block = x[layer * self.n_qubits : (layer + 1) * self.n_qubits]
            # Compute variance of the block
            variance = np.var(block)
            # Map variance to a prime offset δ_l
            delta = self._get_prime_offset(variance)

            # Determine the rotation order based on layer_index mod 3
            if layer_index % 3 == 1:
                rotation_order = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                rotation_order = ['RY', 'RZ', 'RX']

            # Apply rotations on each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute the feature index with the adaptive prime offset
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]

                # Apply three sequential rotations in the determined order
                for gate in rotation_order:
                    if gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
                    elif gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])

            # Apply entanglement operator based on layer_index mod 3
            if layer_index % 3 == 1:
                # Ring entangler: connect qubits in a ring
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            elif layer_index % 3 == 2:
                # Hybrid entangler: first apply ladder then zigzag
                # Ladder entangler
                for q in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
                # Zigzag entangler (next-nearest neighbors)
                for q in range(0, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[q, q + 2])
                for q in range(1, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[q, q + 2])
            else:  # layer_index % 3 == 0
                # Pure ladder entangler
                for q in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
