import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformFixedRotationWithSimplifiedSkip3EntanglementFeatureMap(BaseFeatureMap):
    """
    Uniform Fixed Rotation with Simplified Skip-3 Entanglement Feature Map.

    This feature map encodes 80 input features (normalized to zero mean and unit variance) in a non-trainable, linear manner.
    The steps are as follows:
      1. Reordering: The features are reordered based on a composite metric that integrates the normalized PCA eigenvalue
         magnitudes and the average absolute pairwise correlations. A default interleaved permutation is used if
         none is provided.
      2. Modular Assignment: The reordered features are distributed to qubits using a modulo-based scheme, so that
         in a 10-qubit system each qubit receives 8 features.
      3. Fixed Cyclic Rotations: On each qubit, a fixed cyclic rotation sequence is applied by cycling through
         RX, RY, and RZ gates. The rotation angle for each gate is computed as:
              angle = gamma[j, k] * x_reordered[index]
         where gamma[j, k] is a pre-calibrated scaling factor (e.g., π/2) and index = j + 10*k for k=0,...,7.
      4. Entanglement: Two layers of entanglement are applied:
             - U_chain: A cyclic chain of CZ gates connecting adjacent qubits.
             - U_skip3: An additional skip-3 entanglement layer connecting qubits separated by three positions (modulo 10).

    The overall circuit is given by:
      |Φ(x)⟩ = U_skip3 U_chain (⊗₍j=0₎⁹ ∏₍k=1₎⁸ R_P(γ₍j,k₎ · x_{σ(j+10·(k-1))})) |0⟩^(⊗10)
    where R_P denotes the rotation gate chosen cyclically from {RX, RY, RZ}.
    """

    def __init__(self, n_qubits: int = 10, 
                 gamma: np.ndarray = None, 
                 permutation: np.ndarray = None) -> None:
        """
        Initialize the Uniform Fixed Rotation with Simplified Skip-3 Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. The 80 input features must be evenly divisible by n_qubits.
            gamma (np.ndarray, optional): A 2D numpy array of shape (n_qubits, group_size) containing fixed scaling factors
                for computing rotation angles. If None, defaults to an array filled with π/2.
            permutation (np.ndarray, optional): A 1D numpy array of length 80 representing a permutation of feature
                indices computed from a composite metric. If None, a default interleaved permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % n_qubits != 0:
            raise ValueError(f"n_qubits ({n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // n_qubits  # For 10 qubits, group_size is 8

        # Set the fixed scaling factors gamma
        if gamma is None:
            self.gamma = (np.pi / 2) * np.ones((n_qubits, self.group_size))
        else:
            if gamma.shape != (n_qubits, self.group_size):
                raise ValueError(f"gamma must have shape ({n_qubits}, {self.group_size}).")
            self.gamma = gamma

        # Set the permutation vector for reordering features
        if permutation is None:
            # Default: Create an interleaved permutation by reshaping and transposing
            self.permutation = np.arange(total_features).reshape(self.group_size, n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must have length {total_features}.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Fixed Rotation with Simplified Skip-3 Entanglement Feature Map.

        The input vector x (of shape (80,)) is first reordered using the permutation vector. The reordered features
        are then allocated to the qubits using a modulo assignment. On each qubit j, for each assigned feature
        (indexed by k), a rotation gate is applied cyclically from {RX, RY, RZ} with angle computed as:
            angle = gamma[j, k] * x_reordered[index]
        where index = j + n_qubits*k. Finally, entanglement is introduced via:
            - U_chain: CZ gates connecting adjacent qubits (cyclically).
            - U_skip3: CZ gates connecting qubit j with qubit (j+3) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Reorder the input features
        x_reordered = x[self.permutation]

        # Apply fixed cyclic rotation sequence on each qubit
        for j in range(self.n_qubits):
            for k in range(self.group_size):
                feature_index = j + self.n_qubits * k
                angle = self.gamma[j, k] * x_reordered[feature_index]
                # Cycle through RX, RY, RZ based on k mod 3
                if k % 3 == 0:
                    qml.RX(phi=angle, wires=[j])
                elif k % 3 == 1:
                    qml.RY(phi=angle, wires=[j])
                else:
                    qml.RZ(phi=angle, wires=[j])

        # Entanglement: U_chain - cyclic chain of CZ gates between adjacent qubits
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Entanglement: U_skip3 - CZ gates connecting qubit j with (j+3) modulo n_qubits
        for j in range(self.n_qubits):
            skip3_qubit = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, skip3_qubit])
