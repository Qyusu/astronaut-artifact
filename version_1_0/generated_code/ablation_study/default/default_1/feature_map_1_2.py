import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CompositeBlockRotationFeatureMap(BaseFeatureMap):
    """Composite Block Rotation Feature Map class.

    In this feature map, the 80-dimensional input vector is partitioned into disjoint blocks,
    with each block assigned to a dedicated qubit. Specifically, for a 10-qubit system, the input
    is split into 10 blocks of 8 features. Each qubit applies a series of eight RZ rotations sequentially
    using angles computed as 2π multiplied by the corresponding feature value.

    Following the rotations, an entangling layer is applied. The structure of this entangling layer
    is adaptively calibrated based on a pre-computed separability index: datasets with lower separability
    (i.e. more mixed features) receive a denser entanglement configuration, while datasets with higher
    separability are assigned a sparser entangler. In this implementation, the adaptive strategy is
    realized by adding additional Controlled-Z (CZ) gates for lower separability settings.

    The kernel function is defined as:
        K(x,x') = |⟨0| U†(x') U(x)|0⟩|²,
    where
        U(x) = U_E(x) [ ⊗_{q=1}^{10} ∏_{i=1}^{8} R_z(2π · x_{8(q-1)+i}) ].

    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, n_qubits: int = 10, block_size: int = 8, separability_index: float = 0.5) -> None:
        """Initialize the Composite Block Rotation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            block_size (int, optional): Number of features per qubit (block). Defaults to 8, which gives a total of 80 features.
            separability_index (float, optional): Pre-computed separability index in [0,1] that determines the density of the entangling layer.
                                                  Lower values yield denser entanglement, while higher values lead to sparser entanglers. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = self.n_qubits * self.block_size
        self.separability_index: float = separability_index
        self.scaling: float = 2 * np.pi  # Scaling factor to convert normalized input to rotation angle

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Composite Block Rotation Feature Map.

        The input vector of shape (total_features,) is partitioned into n_qubits blocks, each of size block_size.
        For each qubit, a series of RZ rotations are applied sequentially. Afterwards, an adaptive entangling
        layer is constructed using Controlled-Z gates based on the separability index:
            - If separability_index < 0.5: use a dense entangler with a ring of CZ gates plus next-nearest neighbor
              connections.
            - Otherwise, use a sparser ring entangler with only nearest-neighbor CZ gates.

        Args:
            x (np.ndarray): Input data with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")

        # Apply block rotations: each qubit gets its block of features
        for qubit in range(self.n_qubits):
            # Determine the block of features for this qubit
            start = qubit * self.block_size
            end = start + self.block_size
            block = x[start:end]
            
            # Sequentially apply eight RZ rotations on the qubit
            for feature in block:
                angle = self.scaling * feature
                qml.RZ(phi=angle, wires=[qubit])

        # Adaptive entangling layer
        # Base entangling: a ring of Controlled-Z (CZ) gates between nearest neighbors
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, target])

        # For lower separability, add additional entanglement between next-nearest neighbors
        if self.separability_index < 0.5:
            for qubit in range(self.n_qubits):
                target = (qubit + 2) % self.n_qubits
                qml.CZ(wires=[qubit, target])
