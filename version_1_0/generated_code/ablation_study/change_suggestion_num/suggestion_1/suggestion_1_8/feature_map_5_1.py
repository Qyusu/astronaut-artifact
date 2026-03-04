import numpy as np
import pennylane as qml
from typing import List, Optional
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Covariance-Ordered Global Ring Feature Map.

    This feature map reorders 80 input features based on a non‐trainable covariance matrix pre‐processing step,
    so that features with high mutual correlations are placed adjacently. The reordered features are encoded
    onto qubits using rotation gates with angles π*x, where the rotation axis is assigned cyclically
    (Rz, Rx, Ry) based on the value of the reordered feature index modulo 3. Specifically, for a reordered
    feature x[σ(i)], the qubit assignment is given by (σ(i) mod n_qubits) and the rotation gate is chosen as:
      • if (σ(i) mod 3 == 0): apply RZ
      • if (σ(i) mod 3 == 1): apply RX
      • if (σ(i) mod 3 == 2): apply RY

    After encoding, a global ring entanglement is implemented via CNOT gates connecting each qubit to its neighbor
    (with a closed loop from the last qubit back to the first). The overall circuit is given by:

        U(x) = U_ent * U_enc(x)

    where U_enc(x) is the encoding unitary constructed from the rotation gates and U_ent is the entanglement unitary.
    Note that if no covariance matrix is provided, the identity permutation is used.
    """

    def __init__(
        self,
        n_qubits: int,
        covariance_matrix: Optional[np.ndarray] = None
    ) -> None:
        """Initialize the Covariance-Ordered Global Ring Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (e.g., 10 for a 10-qubit simulator).
            covariance_matrix (Optional[np.ndarray], optional): An 80x80 covariance matrix of the features. This
                matrix is used to compute a permutation ordering of the features so that highly correlated features
                are ordered adjacently. If None, an identity permutation is used. Default is None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Determine the permutation for reordering features based on the covariance matrix
        if covariance_matrix is not None:
            if covariance_matrix.shape != (80, 80):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            self.permutation: List[int] = self._compute_permutation(covariance_matrix)
        else:
            # Use identity permutation if no covariance matrix is provided
            self.permutation = list(range(80))

    def _compute_permutation(self, cov_matrix: np.ndarray) -> List[int]:
        """Compute a permutation ordering of features based on the covariance matrix using a greedy algorithm.

        The algorithm starts with the feature that has the highest total absolute covariance with all other features
        and iteratively selects the next feature that is most correlated (in absolute value) with the last chosen
        feature.

        Args:
            cov_matrix (np.ndarray): An 80x80 covariance matrix.

        Returns:
            List[int]: A permutation (list) of feature indices from 0 to 79 ordered according to their correlations.
        """
        num_features: int = cov_matrix.shape[0]
        remaining = set(range(num_features))

        # Compute the total absolute covariance for each feature (ignoring self-covariance)
        total_cov = np.sum(np.abs(cov_matrix), axis=1) - np.abs(np.diag(cov_matrix))
        # Start with the feature that has the highest overall covariance
        current = int(np.argmax(total_cov))
        permutation = [current]
        remaining.remove(current)

        # Greedily append the feature with maximum absolute covariance to the last selected feature
        while remaining:
            last = permutation[-1]
            next_feature = max(remaining, key=lambda j: np.abs(cov_matrix[last, j]))
            permutation.append(next_feature)
            remaining.remove(next_feature)

        return permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Covariance-Ordered Global Ring Feature Map.

        The circuit performs the following steps:
          1. Reorder the 80 input features using a precomputed permutation (based on the covariance matrix).
          2. For each reordered feature x[σ(i)], encode the feature by applying a rotation gate with angle π*x[σ(i)].
             The encoding is performed on qubit (σ(i) mod n_qubits), and the rotation gate is chosen cyclically:
                - if (σ(i) mod 3 == 0): use RZ
                - if (σ(i) mod 3 == 1): use RX
                - if (σ(i) mod 3 == 2): use RY
          3. Apply a global ring entanglement layer using CNOT gates, where each qubit q controls a CNOT targeting
             qubit ((q + 1) mod n_qubits).

        Args:
            x (np.ndarray): An input data array of shape (80,), with each element normalized to the range [0, 1].
        """
        # Encoding layer: apply rotation gates for each feature in the order determined by the permutation
        for feature_idx in self.permutation:
            angle: float = np.pi * x[feature_idx]
            qubit: int = feature_idx % self.n_qubits
            if feature_idx % 3 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            elif feature_idx % 3 == 1:
                qml.RX(phi=angle, wires=[qubit])
            elif feature_idx % 3 == 2:
                qml.RY(phi=angle, wires=[qubit])

        # Global ring entanglement: apply CNOT gates in a closed loop across all qubits
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        return
