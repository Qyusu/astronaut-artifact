import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicStride7ProbabilisticEntanglementFeatureMap(BaseFeatureMap):
    """
    Dynamic Stride-7 with Probabilistic Entanglement Ordering Feature Map.

    This feature map encodes an 80-dimensional input vector into a quantum state over multiple layers.
    For each of the 8 layers, the feature index for the i-th qubit is computed as:
        k(l, i) = (((l - 1) * 7 + (i - 1)) mod 80) + 1
    which in a 0-indexed implementation becomes:
        feature_index = ((layer * stride) + qubit) % 80, with stride = 7.

    A fixed pseudo-random function f(l) = {0, 1} is determined for each layer using a reproducible seed. 
    For each qubit in layer l:
      - If f(l) = 0 then the rotation order is: R_y(π * x[k]) followed by R_z((π/2) * x[k]).
      - If f(l) = 1 then the rotation order is: R_z((π/2) * x[k]) followed by R_y(π * x[k]).

    In addition, each layer applies an entanglement block which consists of a set of CZ gates. The set of
    entanglement pairs is constructed by taking the union of:
      - Star entanglement: connecting qubit 0 (central qubit) to every other qubit.
      - Ring entanglement: connecting each qubit i to qubit (i+1 mod n_qubits).
    This combined set is then pseudo-randomly permuted for each layer using the same reproducible seed.

    The overall feature map is given by:
        |Φ(x)⟩ = ∏ (layer=1 to 8) [ U_ent^(l) ∏ (qubit=1 to n_qubits) U_rot^(l,i)(x) ] |0⟩^(⊗ n_qubits)
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 7, seed: int = 42) -> None:
        """
        Initialize the Dynamic Stride-7 with Probabilistic Entanglement Ordering Feature Map.

        Args:
            n_qubits (int): Number of qubits. Though the design is independent of the qubit number,
                            it will be executed on a 10-qubit simulator.
            layers (int, optional): Number of layers in the feature map. Defaults to 8.
            stride (int, optional): Stride for cycling through the 80 features. Defaults to 7.
            seed (int, optional): Seed for the fixed pseudo-random functions and permutations. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride
        self.seed: int = seed

        # Set up a reproducible random generator
        rng = np.random.default_rng(self.seed)

        # Precompute the pseudo-random rotation order for each layer: 0 means RY then RZ, 1 means RZ then RY
        self.rotation_flags = rng.integers(low=0, high=2, size=self.layers)

        # Define the base entanglement pairs (union of star and ring entanglement)
        # Star entanglement: central qubit 0 with every other qubit
        star_pairs = [(0, target) for target in range(1, self.n_qubits)]
        # Ring entanglement: each qubit i with qubit (i+1) mod n_qubits
        ring_pairs = [(i, (i + 1) % self.n_qubits) for i in range(self.n_qubits)]
        base_ent_pairs = star_pairs + ring_pairs

        # Precompute a fixed pseudo-random permutation of the entanglement pairs for each layer
        self.entanglement_permutations = []
        for _ in range(self.layers):
            permuted_pairs = list(rng.permutation(base_ent_pairs))
            self.entanglement_permutations.append(permuted_pairs)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Dynamic Stride-7 with Probabilistic Entanglement Ordering Feature Map.

        For each layer l and each qubit i, the feature index is computed as:
            feature_index = ((layer * stride) + i) mod 80
        Then, based on the fixed pseudo-random function f(l), the rotation operations are applied in one of two orders:
            If f(l) == 0:
                R_y(π * x[feature_index]) then R_z((π/2) * x[feature_index])
            If f(l) == 1:
                R_z((π/2) * x[feature_index]) then R_y(π * x[feature_index])
        After the rotations, a set of CZ gates is applied in the predetermined pseudo-random order
        for that layer, interleaving star and ring entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Iterate over each layer
        for layer in range(self.layers):
            # Apply rotation gates to each qubit
            for qubit in range(self.n_qubits):
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]

                # Check the fixed pseudo-random rotation flag for this layer
                if self.rotation_flags[layer] == 0:
                    # Rotation order: RY then RZ
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # Rotation order: RZ then RY
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])

            # Apply the entanglement block in the fixed pseudo-random order for this layer
            for pair in self.entanglement_permutations[layer]:
                qml.CZ(wires=[pair[0], pair[1]])
