import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ContinuousAdaptivePrimeOffsetWithUnifiedHybridEntanglementFeatureMapV8(BaseFeatureMap):
    """Continuous Adaptive Prime Offset with Unified Hybrid Entanglement Feature Map v8.

    This feature map divides an 80-dimensional PCA-reduced input (for example, of MNIST data) into 8 layers,
    each processing 10 features. For each layer l, an offline statistical measure (variance v_l) is computed
    from the block of features. A continuous mapping function f(v_l) maps the variance from the interval [V_min, V_max]
    to a prime offset δ_l selected from the extended prime set {2, 3, 5, 7, 11, 13, 17, 19} via linear interpolation.
    Each qubit in the layer then undergoes three sequential rotations with angles determined by λ · 2π · x, where the
    order of rotations is cyclic, following:
        - l mod 3 = 1: (R_z, R_x, R_y)
        - l mod 3 = 2: (R_x, R_y, R_z)
        - l mod 3 = 0: (R_y, R_z, R_x)
    After the rotations, a unified hybrid entanglement is applied which is a concatenation of a ring entangler,
    a ladder entangler, and a zigzag entangler. The overall unitary transformation U(x) is given by the product over layers
    of these operations, and the kernel is defined as K(x,x') = |⟨0|U†(x') U(x)|0⟩|².
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0, V_min: float = 0.0, V_max: float = 0.5) -> None:
        """Initialize the Continuous Adaptive Prime Offset with Unified Hybrid Entanglement Feature Map v8.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
            V_min (float, optional): Minimum variance expected. Defaults to 0.0.
            V_max (float, optional): Maximum variance expected. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.V_min: float = V_min
        self.V_max: float = V_max
        # Extended prime set for continuous mapping
        self.prime_set = [2, 3, 5, 7, 11, 13, 17, 19]

    def _get_prime_offset(self, variance: float) -> int:
        """Continuously map the variance v_l to a prime offset δ_l from the set {2,3,5,7,11,13,17,19}.

        The mapping linearly interpolates the variance within [V_min, V_max] to an index in the prime set and rounds it.

        Args:
            variance (float): The variance computed from the current layer's features.

        Returns:
            int: The adaptive prime offset δ_l for the layer.
        """
        # Compute normalized ratio (clamped between 0 and 1)
        ratio = (variance - self.V_min) / (self.V_max - self.V_min) if (self.V_max - self.V_min) != 0 else 0
        ratio = max(0.0, min(1.0, ratio))
        # Determine corresponding index in prime_set using linear interpolation
        index = int(np.round(ratio * (len(self.prime_set) - 1)))
        return self.prime_set[index]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Continuous Adaptive Prime Offset with Unified Hybrid Entanglement Feature Map v8 circuit.

        The 80-dimensional input x is split into 8 layers of 10 features each. For each layer l:
          1. Compute the variance v_l of the 10-feature block.
          2. Determine the prime offset δ_l = f(v_l) using a continuous mapping function based on linear interpolation.
          3. For each qubit in the layer, compute the rotation angle as:
                 angle = lambda_scaling * 2π * x[ ((l-1)*10 + q + δ_l) mod 80 ]
             and apply three sequential rotations in an order that depends on l mod 3:
                 - l mod 3 == 1: (R_z, R_x, R_y)
                 - l mod 3 == 2: (R_x, R_y, R_z)
                 - l mod 3 == 0: (R_y, R_z, R_x)
          4. Apply the unified hybrid entanglement U_E^(l) by consecutively applying a ring entangler, a ladder entangler, and a zigzag entangler.

        Args:
            x (np.ndarray): Input data vector of length 80.
        """
        total_features = self.n_qubits * self.reps  # expected to be 80
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Process each layer
        for layer in range(self.reps):
            layer_index = layer + 1  # 1-indexed layer number for decision rules
            # Extract the block corresponding to the current layer and compute its variance
            block = x[layer * self.n_qubits : (layer + 1) * self.n_qubits]
            variance = np.var(block)
            # Obtain the continuous adaptive prime offset δ_l
            delta = self._get_prime_offset(variance)

            # Determine the rotation order based on layer_index mod 3
            if layer_index % 3 == 1:
                rotation_order = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                rotation_order = ['RY', 'RZ', 'RX']

            # Apply rotations for each qubit in this layer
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

            # Apply the unified hybrid entanglement U_E^(l) = U_ring • U_ladder • U_zigzag
            # 1. U_ring: Connect each qubit to its neighbor in a ring structure
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])

            # 2. U_ladder: Entangle qubits in a ladder pattern
            for q in range(0, self.n_qubits - 1, 2):
                qml.CNOT(wires=[q, q + 1])
            for q in range(1, self.n_qubits - 1, 2):
                qml.CNOT(wires=[q, q + 1])

            # 3. U_zigzag: Apply a zigzag entangler connecting qubits with an offset of 2
            for q in range(self.n_qubits - 2):
                qml.CNOT(wires=[q, q + 2])
