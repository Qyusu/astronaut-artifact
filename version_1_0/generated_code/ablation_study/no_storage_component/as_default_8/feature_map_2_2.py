import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedDualLayerGlobalSkipFeatureMap(BaseFeatureMap):
    """
    Enhanced Dual-Layer Global Skip Feature Map.

    This feature map first reorders the 80 PCA-reduced inputs based on descending eigenvalue magnitudes so that
    the most significant features are prioritized. The reordered features are then uniformly distributed among
    the qubits using a modulo-based assignment (8 features per qubit in a 10-qubit system).

    Each qubit applies two consecutive layers of rotations:
      1. The first layer applies an alternating sequence of RX and RZ rotations with fixed scaling factors (gamma),
         encoding the input features linearly.
      2. The second layer applies an identical rotation sequence but with a fixed phase offset through different
         scaling factors (gamma_prime).

    After the rotation stages, a two-tier entanglement is applied. First, a cyclic chain of CZ gates entangles
    sequential qubits (U_chain). Then, a star entanglement layer (U_star) connects a central hub qubit (qubit 0) with
    every other qubit, capturing higher-order, global correlations.

    The overall quantum circuit is given by:
      |Φ(x)⟩ = U_star U_chain (⊗_{j=0}^{9} [∏_{k=1}^{8} R_{P(k)}(γ_k · x_{σ(j+10·(k-1))})
                                             ∏_{k=1}^{8} R'_{P(k)}(γ'_k · x_{σ(j+10·(k-1))})]) |0⟩^{⊗10}
    where U_chain = ∏_{j=0}^{9} CZ_{j,(j+1) mod 10} and U_star = ∏_{j=1}^{9} CZ_{0,j}.
    """

    def __init__(self, n_qubits: int = 10, 
                 gamma: np.ndarray = None, 
                 gamma_prime: np.ndarray = None, 
                 permutation: np.ndarray = None) -> None:
        """
        Initialize the Enhanced Dual-Layer Global Skip Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10. The input dimension is assumed to be 80 and
                                      must be divisible by n_qubits.
            gamma (np.ndarray, optional): A 1D array of length (80 // n_qubits) containing the scaling factors for the
                                            first rotation layer. If None, defaults to an array of ones.
            gamma_prime (np.ndarray, optional): A 1D array of length (80 // n_qubits) containing the scaling factors for the
                                                  second rotation layer (introducing a fixed phase offset). If None,
                                                  defaults to an array of ones.
            permutation (np.ndarray, optional): A 1D array of length 80 representing a permutation of feature indices
                                                  to reorder the input based on PCA eigenvalue magnitudes. If None, a
                                                  default interleaved permutation is used to uniformly distribute the
                                                  features among the qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        total_features = 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80 features.")
        self.group_size = total_features // self.n_qubits  # Number of features per qubit

        # Initialize scaling factors for the first rotation layer (gamma)
        if gamma is None:
            self.gamma = np.ones((self.group_size,))
        else:
            if gamma.shape[0] != self.group_size:
                raise ValueError(f"gamma must be of length {self.group_size}.")
            self.gamma = gamma

        # Initialize scaling factors for the second rotation layer (gamma_prime) introducing a phase offset
        if gamma_prime is None:
            self.gamma_prime = np.ones((self.group_size,))
        else:
            if gamma_prime.shape[0] != self.group_size:
                raise ValueError(f"gamma_prime must be of length {self.group_size}.")
            self.gamma_prime = gamma_prime

        # Initialize permutation vector for reordering input features
        if permutation is None:
            # Create an interleaved permutation:
            # Reshape a sequence [0, 1, ..., 79] into (group_size, n_qubits) then transpose to (n_qubits, group_size)
            # and finally flatten it so that each qubit gets uniformly spaced indices
            self.permutation = np.arange(total_features).reshape(self.group_size, self.n_qubits).T.flatten()
        else:
            if permutation.shape[0] != total_features:
                raise ValueError(f"permutation must be of length {total_features}.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Enhanced Dual-Layer Global Skip Feature Map.

        The input vector x (of length 80) is first reordered using the permutation vector. It is then distributed
        among the qubits in a modulo fashion so that qubit j receives features at indices:
            x[σ(j)], x[σ(j+10)], x[σ(j+20)], ..., x[σ(j+70)].
        On each qubit, two sequential rotation layers are applied:
          - The first layer uses alternating RX and RZ rotations with angles computed as gamma[k] * feature_value.
          - The second layer applies the same sequence with angles computed as gamma_prime[k] * feature_value.
        Finally, a cyclic chain entanglement (using CZ gates between adjacent qubits) is applied, followed by a star
        entanglement layer that entangles qubit 0 with every other qubit.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        total_features = self.n_qubits * self.group_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input x must have length {total_features}.")

        # Reorder input features using the permutation vector
        x_reordered = x[self.permutation]

        # Apply rotation layers on each qubit
        for j in range(self.n_qubits):
            # First rotation layer
            for k in range(self.group_size):
                feature_index = j + self.n_qubits * k
                angle1 = self.gamma[k] * x_reordered[feature_index]
                if k % 2 == 0:
                    qml.RX(phi=angle1, wires=[j])
                else:
                    qml.RZ(phi=angle1, wires=[j])

            # Second rotation layer with phase offset
            for k in range(self.group_size):
                feature_index = j + self.n_qubits * k
                angle2 = self.gamma_prime[k] * x_reordered[feature_index]
                if k % 2 == 0:
                    qml.RX(phi=angle2, wires=[j])
                else:
                    qml.RZ(phi=angle2, wires=[j])

        # First entanglement layer: cyclic chain
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])

        # Second entanglement layer: star entanglement with qubit 0 as the hub
        for j in range(1, self.n_qubits):
            qml.CZ(wires=[0, j])
