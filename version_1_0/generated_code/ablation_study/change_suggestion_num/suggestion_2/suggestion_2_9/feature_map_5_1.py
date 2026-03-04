import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class AdaptiveHybridBlockAlternatingEntanglementPermutationsFeatureMap(BaseFeatureMap):
    """
    Adaptive Hybrid Block with Alternating Entanglement Permutations Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input by dividing it into 10 non-overlapping groups of 8 features each,
    with each group mapped onto one qubit. For each feature within a group, the rotation angles for both RZ and RY gates
    are computed as:

        angle = (α·π + β·δ + γ·η) * x_feature

    where:
      - α, β, and γ are fixed scaling constants (calibrated beforehand),
      - δ is the normalized variance of the group of features, and
      - η is the normalized third central moment (skewness) of the same group.

    The circuit consists of two identical local rotation blocks (each encoding the input features) separated by entanglement layers.
    The first entanglement layer uses a cyclic ring pattern (qubit i → qubit (i+1) mod n),
    while the second entanglement layer reverses the connection order (qubit (i-1) mod n → qubit i),
    thus enhancing global correlations using complementary entanglement patterns.

    The overall operation is given by:

         |Φ(x)⟩ = U_ring^(rev) [ ⨂_(i=1)^(10) ∏_(j=1)^(8) R_z((απ+βδ+γη)x_{ij}) R_y((απ+βδ+γη)x_{ij}) ]
                  U_ring [ ⨂_(i=1)^(10) ∏_(j=1)^(8) R_z((απ+βδ+γη)x_{ij}) R_y((απ+βδ+γη)x_{ij}) ] |0⟩^(⊗10)

    Note: The variance (δ) and third central moment (η) are computed per group from the 8 features assigned to each qubit.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.25) -> None:
        """Initialize the Adaptive Hybrid Block with Alternating Entanglement Permutations Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, a typical value is 10.
            alpha (float, optional): Scaling constant for the π term. Default is 1.0.
            beta (float, optional): Scaling constant for the variance term. Default is 0.5.
            gamma (float, optional): Scaling constant for the third central moment (skewness) term. Default is 0.25.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Adaptive Hybrid Block with Alternating Entanglement Permutations feature map.

        The 80-dimensional input vector is partitioned into groups (of size 8 features per qubit).
        For each group, the normalized variance (δ) and third central moment (η) are computed.
        For every feature in the group, the rotation angle is calculated as:

            angle = (alpha * π + beta * (variance) + gamma * (skewness)) * feature_value

        Two local rotation blocks are applied, one before and one after the first entanglement layer. 
        The first entanglement layer establishes global correlations using a cyclic ring pattern (qubit i → (i+1) mod n_qubits),
        and the second (reversed) entanglement layer uses the reversed pattern (qubit (i-1) mod n_qubits → qubit i).

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Check input dimension
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Ensure that the 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        group_size: int = 80 // self.n_qubits

        # First local rotation block
        for qubit in range(self.n_qubits):
            # Extract the group of features for this qubit
            group_features = x[qubit * group_size:(qubit + 1) * group_size]
            # Compute normalized statistics for the group
            group_mean = np.mean(group_features)
            group_variance = np.var(group_features)
            # Compute third central moment (skewness)
            group_skew = np.mean((group_features - group_mean) ** 3)
            
            # Apply rotations for each feature in the group
            for feature in group_features:
                angle = (self.alpha * np.pi + self.beta * group_variance + self.gamma * group_skew) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # First entanglement layer: cyclic ring pattern (qubit i -> qubit (i+1) mod n_qubits)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # Second local rotation block (repeat the same local encoding as before)
        for qubit in range(self.n_qubits):
            group_features = x[qubit * group_size:(qubit + 1) * group_size]
            group_mean = np.mean(group_features)
            group_variance = np.var(group_features)
            group_skew = np.mean((group_features - group_mean) ** 3)
            
            for feature in group_features:
                angle = (self.alpha * np.pi + self.beta * group_variance + self.gamma * group_skew) * feature
                qml.RZ(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

        # Second entanglement layer: reversed cyclic ring pattern
        # Here, for each qubit, the control is the preceding qubit (i-1 mod n_qubits) and the target is the current qubit.
        for qubit in range(self.n_qubits):
            prev_qubit = (qubit - 1) % self.n_qubits
            qml.CNOT(wires=[prev_qubit, qubit])
