import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SmoothAdaptivePrimeOffsetWithModularLocalEntanglementFeatureMapV9(BaseFeatureMap):
    """Smooth Adaptive Prime Offset with Modular Local Entanglement Feature Map v9.

    This feature map partitions an 80-dimensional PCA-reduced input vector into 8 layers with 10 features each.
    For each layer l, an offline statistic (the variance of the block) is computed and then mapped using a smooth
    nonlinear function of the form:

        f(v_l) = round_to_prime(2 + (11 - 2) * sigmoid((v_l - μ) / σ'))

    where the rounding selects the closest prime from the set {2, 3, 5, 7, 11}.
    The resulting prime offset δ_l is used to cyclically shift the feature index for the encoding rotations. 
    For every qubit in layer l, three rotations are applied with angles given by:

        angle = λ · 2π · x[((l-1)*10 + q + δ_l) mod 80]

    The rotation order cycles based on (l mod 3) as follows:
      - l mod 3 = 1: (R_z, R_x, R_y)
      - l mod 3 = 2: (R_x, R_y, R_z)
      - l mod 3 = 0: (R_y, R_z, R_x)

    In contrast to a global entangler, this design employs a modular per-layer entanglement strategy:
      - Odd-numbered layers (l = 1, 3, 5, 7) use a ladder entangler to foster vertical nearest-neighbor interactions,
      - Even-numbered layers (l = 2, 4, 6, 8) use a ring entangler to capture cyclic local correlations.

    The overall circuit for the feature map is constructed as:

      ∏ₗ [ U_E^(l) · U_R^(l)(x, δ_l) ]

    with U_R^(l) implementing the rotations and U_E^(l) the layer-specific entangler.
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0, offset_mu: float = 0.5, offset_sigma: float = 0.2) -> None:
        """Initialize the Smooth Adaptive Prime Offset with Modular Local Entanglement Feature Map v9.

        Args:
            n_qubits (int): Number of qubits; expected to be 10 for the simulator.
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
            offset_mu (float, optional): The μ parameter for the smooth nonlinear mapping. Defaults to 0.5.
            offset_sigma (float, optional): The σ' parameter controlling the sigmoid steepness. Defaults to 0.2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.offset_mu: float = offset_mu
        self.offset_sigma: float = offset_sigma
        # Define the prime set used for adaptive offset mapping
        self.prime_set = [2, 3, 5, 7, 11]

    def _sigmoid(self, x: float) -> float:
        """Compute the sigmoid of x."""
        return 1 / (1 + np.exp(-x))

    def _get_prime_offset(self, variance: float) -> int:
        """Map the variance vₗ to a prime offset δₗ using a smooth nonlinear function.

        The function computes a continuous value:
            cont = 2 + (11 - 2) * sigmoid((variance - μ) / σ')
        and then rounds it to the nearest prime in the set {2, 3, 5, 7, 11}.

        Args:
            variance (float): The computed variance of the feature block in the layer.

        Returns:
            int: The adaptive prime offset δₗ for the layer.
        """
        cont_value = 2 + (11 - 2) * self._sigmoid((variance - self.offset_mu) / self.offset_sigma)
        # Select the prime closest to the continuous value
        prime_offset = min(self.prime_set, key=lambda p: abs(p - cont_value))
        return prime_offset

    def _ring_entangler(self) -> None:
        """Apply a ring entangler on all qubits: connect qubits in a cyclic chain."""
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

    def _ladder_entangler(self) -> None:
        """Apply a ladder entangler on all qubits: connect qubits in vertical pairs.

        Assumes a two-row arrangement of qubits.
        For instance, with 10 qubits arranged as two rows of 5, connects qubit 0 with 5, 1 with 6, etc.
        """
        half = self.n_qubits // 2
        for i in range(half):
            # Ensure pairing only when a partner exists
            if i + half < self.n_qubits:
                qml.CNOT(wires=[i, i + half])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Smooth Adaptive Prime Offset with Modular Local Entanglement Feature Map v9 circuit.

        The 80-dimensional input x is divided into 8 layers of 10 features each. For each layer l:
          1. Compute the variance vₗ of the 10-feature block.
          2. Compute the prime offset δₗ using the smooth mapping function:
             f(vₗ) = round_to_prime(2 + (11 - 2) * sigmoid((vₗ - μ) / σ')).
          3. For each qubit in the layer, compute the rotation angle:
                 angle = lambda_scaling * 2π * x[((l-1)*10 + q + δₗ) mod 80]
             and apply three sequential rotations in an order determined by l mod 3:
                 - If (l mod 3) == 1: (R_z, R_x, R_y)
                 - If (l mod 3) == 2: (R_x, R_y, R_z)
                 - If (l mod 3) == 0: (R_y, R_z, R_x)
          4. Apply a layer-specific entangler:
             - Odd-numbered layers (l = 1, 3, 5, 7) use a ladder entangler,
             - Even-numbered layers (l = 2, 4, 6, 8) use a ring entangler.

        Args:
            x (np.ndarray): Input data vector of length 80.
        """
        total_features = self.reps * self.n_qubits  # Expected to be 80 for 8 layers of 10 features
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Process each layer sequentially
        for layer in range(self.reps):
            layer_index = layer + 1  # 1-indexed layer number
            # Extract the block corresponding to the current layer
            block = x[layer * self.n_qubits : (layer + 1) * self.n_qubits]
            # Compute the variance of the block
            variance = np.var(block)
            # Obtain the adaptive prime offset δₗ for this layer
            delta = self._get_prime_offset(variance)

            # Determine the rotation order based on layer_index mod 3
            if layer_index % 3 == 1:
                rotation_order = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                rotation_order = ['RY', 'RZ', 'RX']

            # Apply rotations on each qubit in this layer
            for qubit in range(self.n_qubits):
                # Compute the feature index with the adaptive prime offset, using modulo for cyclic indexing
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]
                
                # Apply the three sequential rotations as per the determined order
                for gate in rotation_order:
                    if gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
                    elif gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])

            # Apply the modular local entangler based on the layer parity
            # Odd-numbered layers use the ladder entangler; even-numbered layers use the ring entangler
            if layer_index % 2 == 1:
                self._ladder_entangler()
            else:
                self._ring_entangler()
