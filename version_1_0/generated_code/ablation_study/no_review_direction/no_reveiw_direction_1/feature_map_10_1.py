import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class ContinuousTanhAdaptivePrimeOffsetWithBlendedHybridEntanglementFeatureMapV10(BaseFeatureMap):
    """
    Continuous Tanh Adaptive Prime Offset with Blended Hybrid Entanglement Feature Map v10

    This feature map partitions an 80-dimensional PCA-reduced input vector into 8 layers of 10 features each.
    For each layer l:
      1. The variance vₗ of the 10-feature block is computed (offline statistics may be used to set parameters).
      2. A continuous mapping based on the hyperbolic tangent is applied to compute a prime offset δₗ:
             δₗ = round(2 + (11-2) * ((tanh((vₗ - μ)/γ)+1)/2))
         The result is then mapped to the nearest prime in the set {2, 3, 5, 7, 11}.
      3. For each qubit in the layer, three sequential rotations are applied with rotation angles computed as:
             angle = λ * 2π * x[index]
         where the index is computed in an overlapping, cyclic manner using δₗ as an offset, i.e.,
             index = ((l-1)*10 + q + δₗ) mod 80
      4. The order of the rotations is chosen based on the layer index (1-indexed):
             - if l mod 3 = 1: (R_z, R_x, R_y)
             - if l mod 3 = 2: (R_x, R_y, R_z)
             - if l mod 3 = 0: (R_y, R_z, R_x)
      5. After the rotations, a blended hybrid entanglement operator is applied, consisting of
         a ring entangler followed by a ladder entangler, to capture both cyclic and vertical correlations without increasing circuit depth significantly.

    The overall unitary U(x) is given by the product over all layers:
         U(x) = ∏ₗ [ U_E^(l) · U_R^(l)(x, δₗ) ]
    and the QSVM kernel is defined as:
         K(x,x') = |⟨0|U†(x') U(x)|0⟩|².
    This is a fixed, non-trainable encoding designed for improved noise resilience on NISQ devices.
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0,
                 offset_mu: float = 0.5, offset_gamma: float = 0.2) -> None:
        """Initialize the Continuous Tanh Adaptive Prime Offset with Blended Hybrid Entanglement Feature Map v10.

        Args:
            n_qubits (int): Number of qubits; although the design is general, it will be executed on a 10-qubit simulator.
            reps (int, optional): Number of layers. For 80 features with 10 qubits per layer, default is 8.
            lambda_scaling (float, optional): Scaling factor (λ) applied to the rotation angles. Defaults to 1.0.
            offset_mu (float, optional): The μ parameter for centering the tanh mapping. Defaults to 0.5.
            offset_gamma (float, optional): The γ parameter controlling the steepness of the tanh mapping. Defaults to 0.2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.offset_mu: float = offset_mu
        self.offset_gamma: float = offset_gamma
        # Define the set of primes used for the offset selection
        self.prime_set = [2, 3, 5, 7, 11]

    def _get_prime_offset(self, variance: float) -> int:
        """Map the variance vₗ to a prime offset δₗ using a tanh-based continuous mapping.

        The mapping is defined as:
            continuous_value = 2 + (11-2) * ((tanh((vₗ - μ)/γ) + 1)/2)
        δₗ is then selected as the prime from {2, 3, 5, 7, 11} closest to continuous_value.

        Args:
            variance (float): Variance of the current layer block.

        Returns:
            int: The adaptive prime offset δₗ for the layer.
        """
        continuous_value = 2 + (11 - 2) * ((np.tanh((variance - self.offset_mu) / self.offset_gamma) + 1) / 2)
        prime_offset = min(self.prime_set, key=lambda p: abs(p - continuous_value))
        return prime_offset

    def _ring_entangler(self) -> None:
        """Apply a ring entangler that connects all qubits in a cyclical topology using CNOT gates."""
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

    def _ladder_entangler(self) -> None:
        """Apply a ladder entangler connecting qubits in two rows to promote vertical nearest-neighbor interactions."""
        half = self.n_qubits // 2
        for i in range(half):
            if i + half < self.n_qubits:
                qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Continuous Tanh Adaptive Prime Offset with Blended Hybrid Entanglement Feature Map v10 circuit.

        The 80-dimensional input vector is divided into 8 layers of 10 features each. For each layer l:
          1. Compute the variance vₗ of the block (using np.var on the 10 features).
          2. Compute the adaptive prime offset δₗ with the tanh-based mapping:
                 δₗ = round(2 + (11-2) * ((tanh((vₗ - μ)/γ)+1)/2))
             where δₗ is chosen as the closest prime from {2, 3, 5, 7, 11}.
          3. For each qubit q in the layer, calculate the rotation angle as:
                 angle = lambda_scaling * 2π * x[((l*10) + q + δₗ) mod 80]
             and apply three sequential rotations with an order determined by the layer index:
                 - if l mod 3 = 1: (R_z, R_x, R_y)
                 - if l mod 3 = 2: (R_x, R_y, R_z)
                 - if l mod 3 = 0: (R_y, R_z, R_x)
          4. After applying the rotations on all qubits of the layer, apply the blended hybrid entanglement operator
             by executing a ring entangler followed by a ladder entangler.

        Args:
            x (np.ndarray): Input data vector of length 80 (e.g., from PCA-reduced MNIST data).
        """
        total_features = self.reps * self.n_qubits  # Should be 80 for 8 layers of 10 features each
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Process each layer
        for layer in range(self.reps):
            layer_index = layer + 1  # Use 1-indexed for determining rotation order
            # Extract the 10-feature block for this layer
            block = x[layer * self.n_qubits : (layer + 1) * self.n_qubits]
            # Compute the variance of the block
            variance = np.var(block)
            # Compute the adaptive prime offset using the tanh mapping
            delta = self._get_prime_offset(variance)

            # Determine the rotation order based on the layer index (1-indexed):
            # If layer_index mod 3 == 1: use (R_z, R_x, R_y)
            # If layer_index mod 3 == 2: use (R_x, R_y, R_z)
            # If layer_index mod 3 == 0: use (R_y, R_z, R_x)
            remainder = layer_index % 3
            if remainder == 1:
                rotation_order = ['RZ', 'RX', 'RY']
            elif remainder == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # remainder == 0
                rotation_order = ['RY', 'RZ', 'RX']

            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute the feature index with an overlapping offset
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]

                # Apply the three sequential rotation gates in the specified order
                for gate in rotation_order:
                    if gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])

            # Apply the blended hybrid entanglement operator:
            # First a ring entangler, then a ladder entangler
            self._ring_entangler()
            self._ladder_entangler()
