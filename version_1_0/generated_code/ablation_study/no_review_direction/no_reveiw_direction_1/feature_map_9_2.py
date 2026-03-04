import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class NonlinearAdaptivePrimeOffsetWithTailoredLocalEntanglementConditionalFeatureMapV9(BaseFeatureMap):
    """Nonlinear Adaptive Prime Offset with Tailored Local Entanglement Conditional Feature Map v9.

    This feature map partitions an 80-dimensional PCA-reduced input vector into 8 layers of 10 features each.
    For each layer l, the variance vₗ of the block is computed. The variance is then nonlinearly mapped via a sigmoid
    function to yield a prime offset δₗ according to:
        δₗ = round(2 + (11-2) * sigmoid((vₗ - μ) / γ))
    The rounding is performed by selecting the prime from the set {2, 3, 5, 7, 11} that is closest to the continuous value.

    For each qubit in a layer, three sequential rotations are applied with angles:
        angle = λ · 2π · x[index]
    where the index is computed as ((l-1)*10 + q + δₗ) mod 80. The order of rotations is determined cyclically based on (l mod 3):
      - For l mod 3 = 1: (R_x, R_y, R_z)
      - For l mod 3 = 2: (R_y, R_z, R_x)
      - For l mod 3 = 0: (R_z, R_x, R_y)

    After applying the rotations, a layer-dependent entangler is used. The entanglement topology is chosen conditionally:
      - If the block variance vₗ exceeds a threshold T, a robust ring entangler is applied to enhance cyclic local correlations.
      - Otherwise, a ladder entangler is applied to promote vertical nearest-neighbor interactions.

    The overall unitary U(x) is constructed as a product over layers:
      U(x) = ∏ₗ [ U_E^(l) · U_R^(l)(x, δₗ) ]

    This circuit yields the QSVM kernel:
      K(x,x') = |<0|U†(x') U(x)|0>|²
    while preserving a fixed, linear, and non-trainable encoding of the data.
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0,
                 offset_mu: float = 0.5, offset_gamma: float = 0.2, threshold: float = 0.1) -> None:
        """Initialize the Nonlinear Adaptive Prime Offset with Tailored Local Entanglement Conditional Feature Map v9.

        Args:
            n_qubits (int): Number of qubits; for this design 10 qubits are expected.
            reps (int, optional): Number of layers. Defaults to 8 (resulting in 80 features).
            lambda_scaling (float, optional): Scaling factor (λ) applied to the rotation angles. Defaults to 1.0.
            offset_mu (float, optional): The μ parameter for the sigmoid mapping in the prime offset calculation. Defaults to 0.5.
            offset_gamma (float, optional): The γ parameter controlling the steepness of the sigmoid. Defaults to 0.2.
            threshold (float, optional): Variance threshold T used to decide the entanglement topology. Defaults to 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.offset_mu: float = offset_mu
        self.offset_gamma: float = offset_gamma
        self.threshold: float = threshold
        # Define the prime set from which offsets are selected
        self.prime_set = [2, 3, 5, 7, 11]

    def _sigmoid(self, x: float) -> float:
        """Compute the sigmoid function for a given x.

        Args:
            x (float): Value to compute the sigmoid on.

        Returns:
            float: The sigmoid of x.
        """
        return 1 / (1 + np.exp(-x))

    def _get_prime_offset(self, variance: float) -> int:
        """Map the variance vₗ to a prime offset δₗ using a nonlinear sigmoid mapping.

        The mapping is given by:
            continuous_value = 2 + (11-2) * sigmoid((vₗ - μ) / γ)
        δₗ is then chosen as the prime from the set {2, 3, 5, 7, 11} which is nearest to continuous_value.

        Args:
            variance (float): The variance of the block for the layer.

        Returns:
            int: The adaptive prime offset δₗ for the layer.
        """
        continuous_value = 2 + (11 - 2) * self._sigmoid((variance - self.offset_mu) / self.offset_gamma)
        prime_offset = min(self.prime_set, key=lambda p: abs(p - continuous_value))
        return prime_offset

    def _ring_entangler(self) -> None:
        """Apply a robust ring entangler on all qubits, connecting them in a cyclic chain.

        This operation applies a series of CNOT gates in a ring topology.
        """
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

    def _ladder_entangler(self) -> None:
        """Apply a ladder entangler on the qubits to promote vertical, nearest-neighbor interactions.

        Assumes that qubits can be arranged in two rows. For a 10-qubit system, this
        pairs qubit 0 with 5, 1 with 6, etc.
        """
        half = self.n_qubits // 2
        for i in range(half):
            if i + half < self.n_qubits:
                qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Nonlinear Adaptive Prime Offset with Tailored Local Entanglement Conditional Feature Map v9 circuit.

        The 80-dimensional input vector is divided into 8 layers of 10 features each. For each layer l:
          1. Compute the variance vₗ of the 10-feature block.
          2. Compute the prime offset δₗ using the nonlinear sigmoid mapping:
                δₗ = round(2 + (11-2) * sigmoid((vₗ - μ) / γ))
             where the result is adjusted to the nearest prime in {2, 3, 5, 7, 11}.
          3. For each qubit q in the layer, calculate the rotation angle as:
                angle = lambda_scaling * 2π * x[((l-1)*10 + q + δₗ) mod 80]
             and apply three sequential rotations in the order determined by (l mod 3):
                - If (l mod 3) == 1: (R_x, R_y, R_z)
                - If (l mod 3) == 2: (R_y, R_z, R_x)
                - If (l mod 3) == 0: (R_z, R_x, R_y)
          4. Apply a layer-specific entangler based on the variance:
                - If vₗ > threshold T, apply the robust ring entangler.
                - Otherwise, apply the ladder entangler.

        Args:
            x (np.ndarray): Input data vector of length 80.
        """
        total_features = self.reps * self.n_qubits  # Should be 80 for 8 layers of 10 features each
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Process each layer
        for layer in range(self.reps):
            layer_index = layer + 1  # 1-indexed layer number
            # Extract block corresponding to current layer
            block = x[layer * self.n_qubits : (layer + 1) * self.n_qubits]
            # Compute the variance of the block
            variance = np.var(block)
            # Determine the adaptive prime offset δₗ for this layer
            delta = self._get_prime_offset(variance)

            # Determine rotation order based on layer_index mod 3
            if layer_index % 3 == 1:
                rotation_order = ['RX', 'RY', 'RZ']
            elif layer_index % 3 == 2:
                rotation_order = ['RY', 'RZ', 'RX']
            else:  # layer_index % 3 == 0
                rotation_order = ['RZ', 'RX', 'RY']

            # Apply rotations for each qubit in this layer
            for qubit in range(self.n_qubits):
                # Calculate the cyclic feature index with the adaptive prime offset
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]

                # Apply the three sequential rotation gates according to the determined order
                for gate in rotation_order:
                    if gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])

            # Apply the entanglement strategy conditionally based on the block variance
            if variance > self.threshold:
                # Use the robust ring entangler for high variance blocks
                self._ring_entangler()
            else:
                # Use the ladder entangler for lower variance blocks
                self._ladder_entangler()
