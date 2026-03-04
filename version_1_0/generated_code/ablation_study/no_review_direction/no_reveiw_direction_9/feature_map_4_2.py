import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Path Encoder with Adaptive Group Metrics and Direct Coupling.

    This feature map encodes an 80-dimensional normalized input via two complementary channels:
    1. Global Channel: Computes a rotation angle for each qubit by taking the inner product of the input
       with a fixed weight vector, and applies an R_z rotation.
    2. Adaptive Local Channel: Selects an overlapping group of features for each qubit based on adaptive metrics
       (variance, mutual information, and correlation) with a threshold τ. A weighted sum of the selected features
       is used to compute a local rotation angle applied via an R_y rotation.

    The overall per-qubit operation is:
        R_y(φ_i^(l)) followed by R_z(φ_i^(g)),
    where
        φ_i^(l) = γ * ∑_{j ∈ G^(adap)_i} x[j]  and
        φ_i^(g) = ∑_{j=1}^{80} W[i,j] * x[j].

    After encoding, a ladder entanglement layer is applied by connecting sequential qubits using CNOT gates,
    followed by a direct coupling layer that entangles qubits with sufficiently similar adaptive groups.

    The circuit can be repeated for multiple layers.
    """

    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 1,
                 gamma: float = 1.0,
                 W: np.ndarray = None,
                 adaptive_groups: list = None,
                 local_group_size: int = 10,
                 local_overlap: int = 2,
                 similarity_threshold: int = 2
                 ) -> None:
        """
        Initialize the Dual-Path Encoder with Adaptive Group Metrics and Direct Coupling feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the 80-dimensional input).
            n_layers (int): Number of repeated layers in the circuit. Default is 1.
            gamma (float): Scaling factor for local R_y rotations. Default is 1.0.
            W (np.ndarray): Weight matrix of shape (n_qubits, 80) for the global channel. If None, a default matrix
                            is generated.
            adaptive_groups (list): Optional list of lists specifying the adaptive feature indices for each qubit.
                                    If None, default groups are generated based on local_group_size and local_overlap.
            local_group_size (int): Number of features in each adaptive local group. Default is 10.
            local_overlap (int): Number of overlapping features between consecutive adaptive groups. Default is 2.
            similarity_threshold (int): Minimum number of common features between adaptive groups of two qubits to
                                        trigger direct coupling. Default is 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.gamma: float = gamma
        self.similarity_threshold: int = similarity_threshold

        # Initialize the global weight matrix W
        if W is None:
            # Create a default weight matrix with each row a linear progression from 0.1 to 1.0
            self.W = np.tile(np.linspace(0.1, 1.0, num=80), (n_qubits, 1))
        else:
            self.W = W

        # Generate default adaptive groups if not provided
        if adaptive_groups is None:
            groups = []
            step: int = local_group_size - local_overlap  # effective step between groups
            for i in range(n_qubits):
                start: int = i * step
                end: int = start + local_group_size
                # Ensure the group does not exceed the 80 features
                if end > 80:
                    end = 80
                groups.append(list(range(start, end)))
            self.adaptive_groups = groups
        else:
            self.adaptive_groups = adaptive_groups

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dual-Path Encoder with Adaptive Group Metrics and Direct Coupling.

        For each layer, the procedure is as follows:
          1. For every qubit i, compute two rotation angles:
             - Global channel: φ_i^(g) = sum_{j=0}^{79} W[i,j] * x[j] is applied using an R_z rotation.
             - Adaptive local channel: φ_i^(l) = γ * ∑_{j in G^(adap)_i} x[j] is applied using an R_y rotation.
             The local R_y rotation is applied before the global R_z rotation.
          2. Apply a ladder entanglement layer connecting sequential qubits using CNOT gates.
          3. Apply a direct coupling layer: for every pair of non-adjacent qubits, if the intersection of their
             adaptive groups has size at least 'similarity_threshold', apply a CNOT gate to entangle them.

        Args:
            x (np.ndarray): Input data sample with shape (80,), with values normalized to [0, 1].
        """
        for layer in range(self.n_layers):
            # Step 1: Apply per-qubit dual rotations
            for i in range(self.n_qubits):
                # Compute the global rotation angle using the fixed weight vector for qubit i
                phi_global: float = float(np.dot(self.W[i], x))
                
                # Compute the adaptive local rotation angle as a weighted sum over the selected adaptive group
                group = self.adaptive_groups[i]
                phi_local: float = self.gamma * sum([float(x[j]) for j in group])
                
                # Apply adaptive local channel: R_y rotation with phi_local
                qml.RY(phi=phi_local, wires=[i])
                
                # Apply global channel: R_z rotation with phi_global
                qml.RZ(phi=phi_global, wires=[i])

            # Step 2: Ladder Entanglement - Connect sequential qubits in a chain
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # Step 3: Direct Coupling - Entangle non-adjacent qubits with similar adaptive groups
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    # Skip qubits that are already entangled in the ladder layer (sequential neighbors)
                    if j == i + 1:
                        continue
                    # Determine similarity by computing the overlap of adaptive groups
                    set_i = set(self.adaptive_groups[i])
                    set_j = set(self.adaptive_groups[j])
                    if len(set_i.intersection(set_j)) >= self.similarity_threshold:
                        qml.CNOT(wires=[i, j])
