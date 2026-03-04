import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Fixed Eigenvalue Rescaled Hybrid Map

    This feature map processes an 80-dimensional PCA-reduced input using robust covariance analysis
    to extract overlapping feature windows and fixed eigenvalue weights. The weights are simply normalized
    by dividing each by the maximum weight, preserving the relative differences in amplitude.
    The qubit register (intended to be 10-qubit) is uniformly initialized using Hadamard gates and
    then realigned via a fixed PCA-derived reorientation unitary. The circuit is built with L = 4 layers.
    In each layer, a rotation block is applied where each qubit undergoes three rotations; the rotations
    (Rx, Ry, and Rz) are applied in a cyclically permuted order across layers. Their angles are scaled by
    fixed factors (π/3 for Rx, π for Ry, and π/2 for Rz) and multiplied by the corresponding normalized
    eigenvalue weight and the representative feature extracted from the overlapping window. Following the
    rotation block, a fixed hybrid entanglement layer (composed of nearest-neighbor and predetermined long-
    range CZ gates) is applied to blend local and global correlations.

    Overall the circuit implements the mapping:
    Φ(x) = (∏ₗ₌₁⁴ U_ent^(ℓ) [ ⨂ⱼ₌₁¹⁰ ∏_{k in Oⱼ^(ℓ)} R_{σ^(ℓ)(k)} (θₖ γⱼ x̃ⱼ) ]) U_PCA H^(⊗10)|0⟩^(⊗10),
    where U_PCA is the fixed PCA reorientation unitary.
    """

    def __init__(self, n_qubits: int, reps: int = 4, window_size: int = 16, pca_unitary: np.ndarray = None) -> None:
        """Initialize the Fixed Eigenvalue Rescaled Hybrid Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of layers in the circuit. Default is 4.
            window_size (int, optional): Size of the overlapping feature window extracted from the 80 features. Default is 16.
            pca_unitary (np.ndarray, optional): The fixed PCA-derived reorientation unitary. If None, the identity is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80

        # Use the provided PCA-derived unitary; if absent, default to the identity matrix
        if pca_unitary is None:
            self.pca_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.pca_unitary = pca_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fixed Eigenvalue Rescaled Hybrid Map.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        eps = 1e-8  # small constant to avoid division by zero
        representatives = []
        weights = []

        # Determine stride for overlapping windows across the 80 input features
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        # Extract a representative (median) and compute a weight (variance) for each qubit from its window
        for qubit in range(self.n_qubits):
            start_idx = min(qubit * stride, self.feature_dim - self.window_size)
            window = x[start_idx:start_idx + self.window_size]
            rep = float(np.median(window))
            weight = float(np.var(window))
            representatives.append(rep)
            weights.append(weight)

        # Normalize the eigenvalue weights by dividing by the maximum weight
        max_weight = max(weights) if max(weights) != 0 else eps
        normalized_weights = [w / max_weight for w in weights]

        # Step 1: Uniform initialization using Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Realign the state with the fixed PCA-derived unitary
        qml.QubitUnitary(U=self.pca_unitary, wires=list(range(self.n_qubits)))

        # Define the base rotation gates and their associated scaling factors
        base_gates = [qml.RX, qml.RY, qml.RZ]
        base_factors = [np.pi / 3, np.pi, np.pi / 2]

        # Fixed Hybrid Entanglement Layer
        def fixed_hybrid_entanglement() -> None:
            # Apply nearest-neighbor CZ entanglement in a ring structure
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])
            
            # Apply fixed long-range entanglement if running on 10 qubits
            if self.n_qubits == 10:
                long_range_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
                for pair in long_range_pairs:
                    qml.CZ(wires=[pair[0], pair[1]])

        # Step 2: Apply L = 4 layers of rotation blocks followed by fixed hybrid entanglement layers
        for layer in range(self.reps):
            # Determine cyclic permutation for the rotation order based on the layer index
            shift = layer % 3
            rotation_order = base_gates[shift:] + base_gates[:shift]
            factor_order = base_factors[shift:] + base_factors[:shift]

            # Apply the rotation block on each qubit
            for gate, factor in zip(rotation_order, factor_order):
                for qubit in range(self.n_qubits):
                    # Compute the rotation angle, scaling by the normalized weight and representative feature
                    angle = factor * normalized_weights[qubit] * representatives[qubit]
                    gate(phi=angle, wires=[qubit])

            # Apply the fixed hybrid entanglement layer to blend correlations
            fixed_hybrid_entanglement()

        # End of feature_map. No measurement operations are included.
        return
