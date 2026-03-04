import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Simplified Robust Hadamard Map feature map.

    This feature map implements a simplified strategy to encode 80-dimensional PCA-reduced data into a quantum circuit.
    It first prepares the qubit register in a uniform superposition using Hadamard gates. Then, for each of L layers, the
    circuit uses overlapping feature windows (computed via a robust median of the window) to parameterize rotation blocks.
    In each layer, every qubit undergoes a rotation block with fixed rotations: an Rₓ gate with an angle of (π/4)·(median),
    followed by an Rᵧ gate with an angle of π·(median), and an R_z gate with an angle of (π/2)·(median).
    The order of these rotations alternates between layers to counteract systematic biases. Finally, a partial entanglement
    layer using nearest-neighbor controlled-Z gates is applied to mix local features without overcomplicating the interactions.

    The overall circuit is given by:
      Φ(x) = (∏ₗ U_ent^(ℓ) (⊗ⱼ ∏ₖ R_{σ^(ℓ)}(scaling_factor * xₖ))) H^(⊗ N) |0⟩^(⊗ N),
    where N is the number of qubits (expected to be 10 for the target simulator).
    """

    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16) -> None:
        """Initialize the Simplified Robust Hadamard Map feature map.

        Args:
            n_qubits (int): Number of qubits (the circuit is designed to be independent of n_qubits, but will run on a 10-qubit simulator).
            reps (int, optional): Number of layers. Default is 3.
            window_size (int, optional): Size of the overlapping feature window from the 80-dimensional input. Default is 16.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80  # The dimensionality of the PCA-reduced input

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Robust Hadamard Map.

        The circuit performs the following steps:
          1. Applies a Hadamard gate on each qubit to create a uniform superposition.
          2. For each of L layers:
             a. For each qubit, determine an overlapping feature window from the input vector and compute its median as a robust estimator.
             b. Depending on the layer, choose a rotation order, either [RX, RY, RZ] or [RZ, RY, RX].
             c. Apply a rotation block on each qubit with fixed scaling factors: 
                - first rotation: (π/4)·median
                - second rotation: π·median
                - third rotation: (π/2)·median
             d. Apply a partial entanglement layer by performing nearest-neighbor CZ gates.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        # Step 1: Prepare all qubits in superposition using Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Determine stride for overlapping windows
        # Ensure that the window slides over the 80 features for each qubit
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        # Fixed scaling factors for rotations
        scaling_factors = [np.pi / 4, np.pi, np.pi / 2]

        # Step 2: Apply L layers of rotation blocks and partial entanglement
        for layer in range(self.reps):
            # Alternate the rotation order between layers to counterbalance biases
            if layer % 2 == 0:
                rotation_order = [qml.RX, qml.RY, qml.RZ]  # Order: RX -> RY -> RZ
            else:
                rotation_order = [qml.RZ, qml.RY, qml.RX]  # Order: RZ -> RY -> RX

            # For each qubit, determine the robust feature via overlapping window and apply the rotation block
            for qubit in range(self.n_qubits):
                # Compute starting index for the window; ensure boundary conditions
                start_idx = int(min(qubit * stride, self.feature_dim - self.window_size))
                end_idx = start_idx + self.window_size
                window = x[start_idx:end_idx]
                
                # Compute the median of the window as a robust estimator of the feature value
                robust_val: float = float(np.median(window))

                # Apply the sequence of rotations with fixed scaling factors multiplied by the robust feature value
                # The order of rotations is determined by the layer
                rotation_order[0](phi=scaling_factors[0] * robust_val, wires=[qubit])
                rotation_order[1](phi=scaling_factors[1] * robust_val, wires=[qubit])
                rotation_order[2](phi=scaling_factors[2] * robust_val, wires=[qubit])

            # Apply a partial entanglement layer using nearest-neighbor CZ gates
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])

        # Note: No measurement operations are included in the feature map circuit.