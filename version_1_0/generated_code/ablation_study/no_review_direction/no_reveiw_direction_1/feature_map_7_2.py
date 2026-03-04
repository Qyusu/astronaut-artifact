import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptivePrimeOffsetWithCascadeEntanglerFeatureMapV7(BaseFeatureMap):
    """Adaptive Prime Offset with Cascade Entangler Feature Map v7.

    This feature map partitions an 80-dimensional PCA-reduced vector into 8 layers (each with 10 features).
    For each layer l, an offline computed average variance (v_l) is used to determine a prime offset δ_l
    from the set {2, 3, 5, 7, 11} via a mapping function f. Each qubit in the layer then undergoes three
    sequential rotations with angles λ·2π·x, where the rotation order cycles based on l mod 3 as follows:
        - l mod 3 = 1: (RX, RY, RZ)
        - l mod 3 = 2: (RY, RZ, RX)
        - l mod 3 = 0: (RZ, RX, RY)
    The entanglement is structured differently based on the layer's parity:
        - Odd layers (l odd): apply a pure ring entangler
        - Even layers (l even): apply a cascade entangler that first applies a ring entangler then a ladder entangler
    The overall unitary transformation U(x) is then constructed as the product of these layer unitaries.
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0, V_min: float = 0.0, V_max: float = 0.25) -> None:
        """Initialize the Adaptive Prime Offset with Cascade Entangler Feature Map v7.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
            V_min (float, optional): Minimum expected variance. Defaults to 0.0.
            V_max (float, optional): Maximum expected variance. Defaults to 0.25.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.V_min: float = V_min
        self.V_max: float = V_max

    def _get_prime_offset(self, variance: float) -> int:
        """Map the variance value to a prime offset from the set {2, 3, 5, 7, 11}.

        The mapping partitions the interval [V_min, V_max] into 5 equal segments.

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
        """Construct the Adaptive Prime Offset with Cascade Entangler Feature Map v7 circuit.

        The 80-dimensional PCA-reduced vector x is partitioned into 8 layers of 10 features each.
        For each layer l (1-indexed):
          1. Compute the variance v_l of the 10-feature block.
          2. Determine the prime offset δ_l = f(v_l) from {2, 3, 5, 7, 11}.
          3. For each qubit in the layer (total n_qubits), compute the rotation angle as:
                 angle = lambda_scaling * 2π * x[((l-1)*10 + q + δ_l) mod 80]
             and apply three sequential rotations in an order determined by l mod 3:
                 - l mod 3 == 1: (RX, RY, RZ)
                 - l mod 3 == 2: (RY, RZ, RX)
                 - l mod 3 == 0: (RZ, RX, RY)
          4. Apply an entanglement operator U_E^(l) based on layer parity:
                 - Odd layers (l odd): pure ring entangler
                 - Even layers (l even): cascade entangler (ring entangler followed by ladder entangler)

        Args:
            x (np.ndarray): Input data vector of length 80.
        """
        total_features = self.n_qubits * self.reps  # Expected to be 80
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Process each layer (using 0-indexing internally and 1-indexing for decision rules)
        for layer in range(self.reps):
            layer_index = layer + 1  # Convert to 1-index for decision making
            # Extract the block for the current layer and compute its variance
            block = x[layer * self.n_qubits : (layer + 1) * self.n_qubits]
            variance = np.var(block)
            # Get the adaptive prime offset δ_l
            delta = self._get_prime_offset(variance)
            
            # Determine the rotation order based on layer_index mod 3
            if layer_index % 3 == 1:
                rotation_order = ['RX', 'RY', 'RZ']
            elif layer_index % 3 == 2:
                rotation_order = ['RY', 'RZ', 'RX']
            else:  # layer_index % 3 == 0
                rotation_order = ['RZ', 'RX', 'RY']
            
            # Apply rotations for each qubit in this layer
            for qubit in range(self.n_qubits):
                # Compute the feature index with the adaptive prime offset
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]
                
                # Apply the three sequential rotations in the determined order
                for gate in rotation_order:
                    if gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Apply entanglement based on layer parity
            if layer_index % 2 == 1:
                # Odd layer: apply a pure ring entangler
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Even layer: apply a cascade entangler (ring entangler followed by ladder entangler)
                # First, apply the ring entangler
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
                
                # Next, apply the ladder entangler to capture extended correlations
                for q in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
