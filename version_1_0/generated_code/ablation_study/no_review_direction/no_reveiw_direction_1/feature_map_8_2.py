import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class AdaptiveContinuousPrimeOffsetWithGlobalCascadeEntanglerFeatureMapV8(BaseFeatureMap):
    """Adaptive Continuous Prime Offset with Global Cascade Entangler Feature Map v8.

    This feature map partitions an 80-dimensional PCA-reduced input vector into 8 layers with 10 features each.
    For each layer l, a statistical measure (the variance of the block) is computed and processed with a fixed
    piecewise-linear mapping function f that outputs a continuous offset δₗ. This offset is rounded to the nearest
    prime from the set {2, 3, 5, 7, 11, 13, 17, 19} and is used to cyclically shift the starting index for the features
    used in the encoding rotations. For each qubit in the layer, three rotations are applied with angles set to
    λ · 2π · x, where the order of rotations is determined by l mod 3 as follows:
      - l mod 3 == 1: (Rₓ, R_y, R_z)
      - l mod 3 == 2: (R_y, R_z, Rₓ)
      - l mod 3 == 0: (R_z, Rₓ, R_y)
    After encoding the features for a layer via these rotations, a fixed global cascade entangler U_E is applied.
    This global entangler is implemented as a fixed sequence of entangling gates exhibiting ring, ladder, and zigzag
    connectivity, ensuring robust local and non-local entanglement across all qubits.

    The overall unitary is constructed as the product over layers:
        U(x) = ∏ₗ [ U_E · U_R^(l)(x, δₗ) ]
    and the QSVM kernel is given by:
        K(x, x') = |⟨0| U†(x') U(x) |0⟩|²
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0, V_min: float = 0.0, V_max: float = 0.5) -> None:
        """Initialize the Adaptive Continuous Prime Offset with Global Cascade Entangler Feature Map v8.

        Args:
            n_qubits (int): Number of qubits; expected to be 10 for the simulator.
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
            V_min (float, optional): Minimum expected variance for mapping. Defaults to 0.0.
            V_max (float, optional): Maximum expected variance for mapping. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.V_min: float = V_min
        self.V_max: float = V_max
        # Define the extended prime set used for adaptive offset mapping
        self.prime_set = [2, 3, 5, 7, 11, 13, 17, 19]

    def _get_prime_offset(self, variance: float) -> int:
        """Map the variance vₗ to a prime offset δₗ using a fixed, non-trainable piecewise-linear function.

        This function linearly interpolates variance in [V_min, V_max] to an index of the prime set and returns the
        corresponding prime number.

        Args:
            variance (float): The computed variance for the layer.

        Returns:
            int: The adaptive prime offset δₗ for the layer.
        """
        # Normalize the variance to a value between 0 and 1 (clamped)
        if self.V_max - self.V_min == 0:
            ratio = 0
        else:
            ratio = (variance - self.V_min) / (self.V_max - self.V_min)
        ratio = max(0.0, min(1.0, ratio))

        # Map the normalized value to an index in the prime_set
        index = int(np.round(ratio * (len(self.prime_set) - 1)))
        return self.prime_set[index]

    def _global_cascade_entangler(self) -> None:
        """Apply the fixed global cascade entangler U_E, which concatenates ring, ladder, and zigzag entanglers.
        """
        # 1. Ring entangler: connect qubits in a ring configuration
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # 2. Ladder entangler: entangle adjacent pairs in two staggered sets
        for q in range(0, self.n_qubits - 1, 2):
            qml.CNOT(wires=[q, q + 1])
        for q in range(1, self.n_qubits - 1, 2):
            qml.CNOT(wires=[q, q + 1])

        # 3. Zigzag entangler: connect qubits with an offset of 2 to capture non-local correlations
        for q in range(self.n_qubits - 2):
            qml.CNOT(wires=[q, q + 2])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Adaptive Continuous Prime Offset with Global Cascade Entangler Feature Map v8 circuit.

        The 80-dimensional input x is divided into 8 layers of 10 features each. For each layer l:
          1. Compute the variance vₗ of the 10-feature block.
          2. Determine the prime offset δₗ = f(vₗ) using a fixed piecewise-linear mapping.
          3. For each qubit in the layer, compute the rotation angle as:
                 angle = lambda_scaling * 2π * x[((l-1)*10 + q + δₗ) mod 80]
             and sequentially apply three rotations in an order determined by l mod 3:
                 - l mod 3 == 1: (Rₓ, R_y, R_z)
                 - l mod 3 == 2: (R_y, R_z, Rₓ)
                 - l mod 3 == 0: (R_z, Rₓ, R_y)
          4. Apply a fixed global cascade entangler U_E, which is a concatenation of ring, ladder, and zigzag entanglers.

        Args:
            x (np.ndarray): Input data vector of length 80.
        """
        total_features = self.n_qubits * self.reps  # expected to be 80 for 8 layers of 10 features
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Process each layer sequentially
        for layer in range(self.reps):
            layer_index = layer + 1  # Convert to 1-indexed layer number for decision rules
            # Extract the block corresponding to the current layer
            block = x[layer * self.n_qubits: (layer + 1) * self.n_qubits]
            # Compute the statistical measure (variance) of the block; a more robust measure could be used
            variance = np.var(block)
            # Obtain the adaptive continuous prime offset δₗ for this layer
            delta = self._get_prime_offset(variance)

            # Determine the rotation order based on layer_index mod 3 as specified
            if layer_index % 3 == 1:
                rotation_order = ['RX', 'RY', 'RZ']
            elif layer_index % 3 == 2:
                rotation_order = ['RY', 'RZ', 'RX']
            else:  # layer_index % 3 == 0
                rotation_order = ['RZ', 'RX', 'RY']

            # Apply the rotations on each qubit for this layer
            for qubit in range(self.n_qubits):
                # Compute the feature index with the adaptive prime offset; use modulo to wrap around
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]
                
                # Apply three sequential rotations as per the determined order
                for gate in rotation_order:
                    if gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])

            # Apply the fixed global cascade entangler after the rotations of the layer
            self._global_cascade_entangler()
