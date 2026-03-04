import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class PiecewiseLinearAdaptivePrimeOffsetWithDualStageEntanglementFeatureMapV10(BaseFeatureMap):
    """
    Piecewise Linear Adaptive Prime Offset with Dual-Stage Entanglement Feature Map v10

    This feature map partitions an 80-dimensional PCA-reduced input vector into 8 layers of 10 features each.
    For each layer l:
      1. The variance vₗ of the 10-feature block is computed.
      2. The variance is normalized using preset thresholds T_low and T_high and then mapped via a
         piecewise linear function to an index:
             indexₗ = clamp(round(((vₗ - T_low) / (T_high - T_low)) * (|P| - 1)), 0, |P| - 1)
         where P = {2, 3, 5, 7, 11}. The corresponding prime in P is chosen as the offset δₗ.
      3. For each qubit in the layer, three sequential rotations are applied with angles computed as
             angle = λ · 2π · x[((l-1)*10 + q + δₗ) mod 80],
         where the rotation order depends on l mod 3:
             - if l mod 3 = 1: (Rₓ, R_z, R_y)
             - if l mod 3 = 2: (R_z, R_y, Rₓ)
             - if l mod 3 = 0: (R_y, Rₓ, R_z)
      4. The entanglement operator is executed in two stages:
             a. Stage one applies a ring entangler to qubits 1–5 and a ladder entangler to qubits 6–10.
             b. Stage two applies a shallow inter-group CNOT to fuse the two subgroups.

    The overall unitary is given by the product over the layers:
         U(x) = Πₗ [ U_E^(l) · U_R^(l)(x, δₗ) ],
    and the QSVM kernel is computed as the squared inner product between these layered unitaries.

    Note: Offline calibration (e.g., Bit Flip Tolerance) may be integrated externally to improve error mitigation.
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0, 
                 T_low: float = 0.0, T_high: float = 0.25) -> None:
        """Initialize the Piecewise Linear Adaptive Prime Offset with Dual-Stage Entanglement Feature Map v10.

        Args:
            n_qubits (int): Number of qubits. For this design, it is expected to be 10.
            reps (int, optional): Number of layers. With 80 features and 10 qubits per layer, default is 8.
            lambda_scaling (float, optional): Scaling factor (λ) applied to the rotation angles. Defaults to 1.0.
            T_low (float, optional): Lower threshold for variance normalization. Defaults to 0.0.
            T_high (float, optional): Upper threshold for variance normalization. Defaults to 0.25.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.T_low: float = T_low
        self.T_high: float = T_high
        # Define the discrete prime set P
        self.prime_set = [2, 3, 5, 7, 11]
        
        # Optional: Ensure that the design assumes a 10-qubit system for the entanglement stages
        if self.n_qubits != 10:
            raise ValueError(f"This feature map is designed for a 10-qubit system, but got n_qubits={self.n_qubits}.")

    def _get_prime_offset(self, variance: float) -> int:
        """Map the variance vₗ to a prime offset δₗ using a piecewise linear function.

        The mapping is defined as:
            indexₗ = round(((vₗ - T_low) / (T_high - T_low)) * (|P| - 1)) clamped to [0, |P|-1]
            δₗ = P[indexₗ]

        Args:
            variance (float): Variance of the current 10-feature block.

        Returns:
            int: The adaptive prime offset δₗ for the layer.
        """
        # Compute the raw index value
        raw_index = ((variance - self.T_low) / (self.T_high - self.T_low)) * (len(self.prime_set) - 1)
        rounded_index = int(np.round(raw_index))
        # Clamp the index to ensure it is within valid range
        index = int(np.clip(rounded_index, 0, len(self.prime_set) - 1))
        return self.prime_set[index]

    def _dual_stage_entangler(self) -> None:
        """Apply the dual-stage entanglement operator:

        Stage 1:
          - Apply a ring entangler on qubits 1–5 (indices 0 to 4).
          - Apply a ladder entangler on qubits 6–10 (indices 5 to 9).
        Stage 2:
          - Fuse the two subgroups using an inter-group CNOT (from qubit 5 of group1 to qubit 6 of group2).
        """
        # Define subgroup indices explicitly for a 10-qubit system
        group1 = [0, 1, 2, 3, 4]
        group2 = [5, 6, 7, 8, 9]

        # Stage 1a: Ring entangler on group1
        for i in range(len(group1) - 1):
            qml.CNOT(wires=[group1[i], group1[i + 1]])
        qml.CNOT(wires=[group1[-1], group1[0]])

        # Stage 1b: Ladder entangler on group2
        for i in range(len(group2) - 1):
            qml.CNOT(wires=[group2[i], group2[i + 1]])

        # Stage 2: Inter-group CNOT coupling (fuse the subgroups)
        qml.CNOT(wires=[group1[-1], group2[0]])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Piecewise Linear Adaptive Prime Offset with Dual-Stage Entanglement Feature Map v10 circuit.

        The 80-dimensional input vector is divided into 8 layers of 10 features each. For each layer l:
          1. Extract the corresponding 10-feature block and compute its variance vₗ.
          2. Compute the adaptive prime offset δₗ via a piecewise linear mapping based on preset thresholds T_low and T_high.
          3. For each qubit in the layer, calculate the rotation angle as:
                 angle = lambda_scaling * 2π * x[((l*10) + q + δₗ) mod 80]
             and apply three sequential rotations in an order that depends on l mod 3:
                 - if l mod 3 = 1: (Rₓ, R_z, R_y)
                 - if l mod 3 = 2: (R_z, R_y, Rₓ)
                 - if l mod 3 = 0: (R_y, Rₓ, R_z)
          4. Apply the dual-stage entanglement operator after the rotations of each layer.

        Args:
            x (np.ndarray): Input data vector of length 80 (e.g., from PCA-reduced MNIST data).
        """
        total_features = self.reps * self.n_qubits  # Expected to be 80
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Process each layer
        for layer in range(self.reps):
            layer_index = layer + 1  # 1-indexed layer number for determining rotation order
            # Extract 10-feature block for the current layer
            block = x[layer * self.n_qubits : (layer + 1) * self.n_qubits]
            # Compute variance of the block
            variance = np.var(block)
            # Compute the adaptive prime offset δₗ using the piecewise linear mapping
            delta = self._get_prime_offset(variance)

            # Determine rotation order based on layer (using 1-indexed layer number):
            # l mod 3 = 1: (Rₓ, R_z, R_y)
            # l mod 3 = 2: (R_z, R_y, Rₓ)
            # l mod 3 = 0: (R_y, Rₓ, R_z)
            remainder = layer_index % 3
            if remainder == 1:
                rotation_order = ['RX', 'RZ', 'RY']
            elif remainder == 2:
                rotation_order = ['RZ', 'RY', 'RX']
            else:  # remainder == 0
                rotation_order = ['RY', 'RX', 'RZ']

            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Overlapping feature index: ((layer * 10) + qubit + δₗ) mod 80
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]

                # Apply the three sequential rotation gates in the order determined above
                for gate in rotation_order:
                    if gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])

            # Apply the dual-stage entanglement operator for the current layer
            self._dual_stage_entangler()
