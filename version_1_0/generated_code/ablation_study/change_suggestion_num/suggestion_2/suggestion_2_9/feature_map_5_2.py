import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class RefinedHybridBlockStaggeredPermutedRingEntanglementFeatureMap(BaseFeatureMap):
    """
    Refined Hybrid Block with Staggered Permuted Ring Entanglement Feature Map.

    This feature map encodes an 80-dimensional input (preprocessed via PCA) by dividing it into 10 groups,
    each corresponding to one qubit and comprising 8 features. For every feature in a group, two sequential rotations
    (RZ and RY) are applied with rotation angles computed as:

       angle = (α * π + β * δ + γ * μ) * x

    where
      - α, β, and γ are predetermined scaling constants,
      - δ is the normalized variance of the group, and
      - μ is an additional statistical measure (here, the normalized mean absolute deviation).

    After the local rotations, two entanglement cycles are implemented. The first uses a standard cyclic ring
    connectivity (qubit i → qubit (i+1) mod n), while the second cycle first applies a fixed permutation
    (a cyclic shift by two positions) and then re-applies the cyclic ring entanglement over the permuted order.

    The overall circuit is given by:

      |Φ(x)⟩ = U_ring^(P) [ ⨂_{i=1}^{10} ∏_{j=1}^{8} R_z((απ+βδ+γμ)x_{ij}) R_y((απ+βδ+γμ)x_{ij}) ]
                U_ring [ ⨂_{i=1}^{10} ∏_{j=1}^{8} R_z((απ+βδ+γμ)x_{ij}) R_y((απ+βδ+γμ)x_{ij}) ] |0⟩^(⊗10).

    Note: The normalized mean absolute deviation (μ) is computed as the mean of the absolute deviations from the mean
    of the group. The fixed permutation is implemented as a cyclic shift by two qubit positions.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.25) -> None:
        """Initialize the Refined Hybrid Block with Staggered Permuted Ring Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Expect 10 for an 80-dimensional input.
            alpha (float, optional): Scaling constant for the π term. Default is 1.0.
            beta (float, optional): Scaling constant for the variance term. Default is 0.5.
            gamma (float, optional): Scaling constant for the mean absolute deviation term. Default is 0.25.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Refined Hybrid Block with Staggered Permuted Ring Entanglement feature map.

        The 80-dimensional input vector is divided into equal groups (8 features per qubit). For each group, the
        normalized variance (δ) and normalized mean absolute deviation (μ) are computed. For every feature in the group,
        the rotation angle is defined as:

            angle = (alpha * π + beta * variance + gamma * mad) * feature_value

        The circuit applies two identical layers of local rotations interleaved with two entanglement cycles. The first
        entanglement cycle uses a standard cyclic ring (qubit i → qubit (i+1) mod n_qubits). The second cycle applies a
        fixed permutation (implemented as a cyclic shift by two positions) and then applies a cyclic ring entanglement
        over the permuted qubit order.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Ensure 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        group_size: int = 80 // self.n_qubits

        # First local rotation block
        for qubit in range(self.n_qubits):
            # Extract group of 8 features for the current qubit
            group_features = x[qubit * group_size:(qubit + 1) * group_size]
            group_mean = np.mean(group_features)
            group_variance = np.var(group_features)  # normalized variance
            group_mad = np.mean(np.abs(group_features - group_mean))  # normalized mean absolute deviation
            
            # Apply RZ and RY rotations for each feature in the group
            for feature in group_features:
                angle = (self.alpha * np.pi + self.beta * group_variance + self.gamma * group_mad) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # First entanglement cycle: standard cyclic ring connectivity
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # Second local rotation block (repeat the same local rotations)
        for qubit in range(self.n_qubits):
            group_features = x[qubit * group_size:(qubit + 1) * group_size]
            group_mean = np.mean(group_features)
            group_variance = np.var(group_features)
            group_mad = np.mean(np.abs(group_features - group_mean))
            
            for feature in group_features:
                angle = (self.alpha * np.pi + self.beta * group_variance + self.gamma * group_mad) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # Second entanglement cycle: apply a fixed permutation before cyclic ring entanglement
        # Implement a cyclic shift permutation by two positions
        permuted_order = [ (i + 2) % self.n_qubits for i in range(self.n_qubits) ]

        # Apply cyclic ring entanglement over the permuted qubit order
        for idx in range(self.n_qubits):
            control = permuted_order[idx]
            target = permuted_order[(idx + 1) % self.n_qubits]
            qml.CNOT(wires=[control, target])
