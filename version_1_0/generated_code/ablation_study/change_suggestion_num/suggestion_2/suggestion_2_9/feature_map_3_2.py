import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CyclicBlockRotationHybridFixedVarianceScalingFeatureMap(BaseFeatureMap):
    """
    Cyclic Block Rotation with Hybrid Fixed-Variance Scaling Feature Map.

    In this design, the 80 input features are divided into groups corresponding to the number of qubits.
    For a 10-qubit implementation, the 80 features are partitioned into 10 groups of 8 features each.
    For every feature in a group assigned to qubit i, the rotation angles for RY and RZ gates are computed using
    a hybrid scaling approach. Specifically, each angle is given by:

        (α · π + β · δ_{ij}) · x_k

    where x_k is the kth normalized feature, α and β are fixed non-trainable parameters (with α = β = 1 recovering
    the original formulation), and δ_{ij} is a fixed precomputed factor defined as:

        δ_{ij} = π · 𝜎̃_k

    with 𝜎̃_k representing the normalized variance of the kth feature. This layerwise encoding is followed by
    a cyclic ring entanglement, where CNOT gates are applied between qubit i and qubit (i+1 mod n_qubits) to
    introduce global correlations in the circuit.

    The overall unitary transformation can be expressed as:

        |Φ(x)⟩ = ∏_{l=1}^L [ U_ring · (⊗_{i=1}^{n_qubits} ∏_{j=1}^{group_size} RZ((απ + β δ_{ij})·x_{ij})
                   RY((απ + β δ_{ij})·x_{ij}) )] |0⟩^(⊗ n_qubits)

    where group_size = 80 / n_qubits. This design is independent of the number of qubits, provided that
    the number of input features is divisible by n_qubits. For this implementation, the code is executed on a
    10-qubit simulator (yielding a group size of 8).
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, reps: int = 1, delta_factors: np.ndarray = None) -> None:
        """Initialize the Cyclic Block Rotation with Hybrid Fixed-Variance Scaling Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, a common choice is 10.
            alpha (float, optional): Scaling multiplier for π. Default is 1.0.
            beta (float, optional): Scaling multiplier for the fixed variance factors. Default is 1.0.
            reps (int, optional): Number of repetitions (layers) of the encoding and entanglement blocks. Default is 1.
            delta_factors (np.ndarray, optional): Precomputed fixed variance factors for each feature, expected
                                                  to be a 1D array of length 80. If None, defaults to a zero vector,
                                                  effectively reducing the transformation to (alpha·π)·x.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.reps: int = reps
        
        # If no delta_factors are provided, default to a zero vector of length 80.
        if delta_factors is None:
            self.delta_factors = np.zeros(80)
        else:
            if delta_factors.shape[0] != 80:
                raise ValueError(f"delta_factors must be a 1D numpy array of length 80, but got array with shape {delta_factors.shape}.")
            self.delta_factors = delta_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cyclic Block Rotation with Hybrid Fixed-Variance Scaling feature map.

        The input 80-dimensional feature vector x is partitioned into non-overlapping groups, each assigned to a qubit.
        For every feature in a group, the rotation angles for the RY and RZ gates are computed as:

            angle = (alpha · π + beta · δ) · x_feature

        where δ is the corresponding fixed variance factor from the precomputed delta_factors array. After applying
        local rotations on all qubits, a cyclic ring entanglement layer is employed by applying CNOT gates between each
        qubit and its consecutive neighbor (with wrapping from the last qubit back to the first).

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Ensure that the 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        group_size: int = 80 // self.n_qubits

        # Repeat the encoding and entanglement layers as specified by reps
        for _ in range(self.reps):
            # Local encoding on each qubit
            for qubit in range(self.n_qubits):
                for j in range(group_size):
                    feature_index = qubit * group_size + j
                    # Compute the rotation angle using the hybrid scaling scheme
                    angle = (self.alpha * np.pi + self.beta * self.delta_factors[feature_index]) * x[feature_index]
                    # Apply RY rotation
                    qml.RY(phi=angle, wires=[qubit])
                    # Apply RZ rotation
                    qml.RZ(phi=angle, wires=[qubit])

            # Apply cyclic ring entanglement by connecting each qubit to its next neighbor
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
