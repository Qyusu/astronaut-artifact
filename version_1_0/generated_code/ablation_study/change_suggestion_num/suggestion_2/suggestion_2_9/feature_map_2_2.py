import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class VarianceWeightedGlobalProjectionFeatureMap(BaseFeatureMap):
    """Variance-Weighted Global Projection with Hybrid Entanglement feature map.

    This feature map projects an 80-dimensional input vector onto 10 qubits using a fixed weight matrix W,
    whose elements are derived from the normalized variances of the input features. For each qubit, a rotation
    angle φ is computed as the weighted sum over all 80 features. The qubit is then encoded using sequential
    RZ and RY rotations with the angle φ. Following the encoding, a hybrid entanglement layer is applied:
    it first entangles adjacent qubits in a ladder connectivity fashion and then applies an all-to-all entanglement
    scheme, thereby capturing both local and global correlations.

    The circuit is intended to be executed on a 10-qubit simulator. It does not depend on the number of qubits
    in its design, but the input feature dimension and weight matrix must be consistent with that design.
    
    Formula:
    |Φ(x)⟩ = U_hybrid ( ⨂_{i=1}^{10} R_z(φ_i) R_y(φ_i) ) |0⟩^⊗10,  where φ_i = Σ_{j=1}^{80} W_{ij} x_j,
    and U_hybrid comprises sequential ladder and all-to-all entanglement layers.
    """

    def __init__(self, n_qubits: int, W: np.ndarray = None) -> None:
        """Initialize the Variance-Weighted Global Projection Feature Map.

        Args:
            n_qubits (int): Number of qubits (for an 80-dimensional input, n_qubits should be 10).
            W (np.ndarray, optional): A weight matrix of shape (n_qubits, 80) derived from normalized variances.
                                        If not provided, it defaults to a matrix of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Initialize the weight matrix W. It must have shape (n_qubits, 80).
        if W is None:
            self.W = np.ones((n_qubits, 80))
        else:
            if W.shape != (n_qubits, 80):
                raise ValueError(f"Weight matrix W must have shape ({n_qubits}, 80), but got {W.shape}.")
            self.W = W

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map using the 80-dimensional input vector.

        The circuit first computes a rotation angle φ_i for each qubit as the weighted sum over all 80 input features,
        using the fixed weight matrix W. Each qubit is then encoded by applying R_z(φ_i) and R_y(φ_i) rotations.
        Following the data encoding, a hybrid entanglement layer is applied: a ladder connectivity pattern (entangling
        adjacent qubits) is first executed, succeeded by an all-to-all entanglement scheme (entangling every pair of qubits).

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Global projection: for each qubit, calculate φ_i as the weighted sum of all input features
        for qubit in range(self.n_qubits):
            phi = np.sum(self.W[qubit, :] * x)
            # Apply R_z rotation with the computed angle
            qml.RZ(phi=phi, wires=[qubit])
            # Apply R_y rotation with the computed angle
            qml.RY(phi=phi, wires=[qubit])

        # Hybrid entanglement layer
        # 1. Ladder connectivity: entangle each adjacent pair of qubits
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])

        # 2. All-to-all entanglement: entangle every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
