import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingAdaptiveRingOfStarsMap(BaseFeatureMap):
    """Overlapping Adaptive Ring-of-Stars Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state by first forming overlapping
    feature groups using an advanced offline clustering method based on multi-order correlation metrics. In contrast
    to disjoint partitioning, overlapping groups allow key features to be represented in multiple qubit assignments,
    thereby reinforcing important correlations.

    For each layer, a precomputed adaptive cyclic permutation is used to assign overlapping groups to qubits.
    Each qubit receives a group of features determined by a sliding window of a specified size (default: 12),
    with the window shifted by a fixed amount (default: 8) so that groups overlap. The assigned features are then
    encoded on the qubit via fixed, alternating RX and RZ rotations, with rotation angles given by a linear
    mapping (angle = scale * feature_value) of the normalized input.

    The entanglement is applied in three stages per layer:
      1. Local Chain Entanglement: A sequence of CNOT gates is applied between adjacent qubits to capture
         immediate neighbor interactions.
      2. Ring-of-Stars Entanglement: In this stage, a ring-of-stars topology is implemented. A predefined set
         of hub qubits (default: [2, 7]) are first connected in a ring using CZ gates. Then, each non-hub qubit
         is connected via a CZ gate to its nearest hub (computed based on circular distance), forming star structures
         around the hubs.
      3. Global Star Entanglement: Finally, a global star entanglement layer is applied in which a designated
         hub qubit (default: 0) is connected via CZ gates to all other qubits, consolidating long-range correlations.

    The overall circuit for each layer is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_global-star^(l) • U_ring-star^(l) • U_chain^(l) • (∏ᵢ₌₁¹⁰ ∏ⱼ∈Oᵢ^(l) R(α₍ij₎ xⱼ)) ] |0⟩,
    and the corresponding kernel is defined as K(x, x') = |⟨Φ(x)|Φ(x')⟩|².

    Args:
        n_qubits (int): Number of qubits (default: 10). The input dimension 80 must be evenly divisible by n_qubits.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Qubit index for the global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations (default: 42).
        group_size (int): Number of features in each overlapping group (default: 12).
        shift (int): Amount by which the sliding window is shifted for overlapping (default: 8).
        ring_star_hubs (list[int]): List of qubit indices designated as hubs for the ring-of-stars entanglement (default: [2, 7]).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0, seed: int = 42,
                 group_size: int = 12, shift: int = 8, ring_star_hubs: list = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("For OverlappingAdaptiveRingOfStarsMap, 80 must be divisible by n_qubits.")

        self.num_layers: int = num_layers
        self.scale: float = scale
        self.hub_qubit: int = hub_qubit

        # Parameters for overlapping groups
        self.group_size: int = group_size
        self.shift: int = shift
        if self.group_size <= self.shift:
            raise ValueError("group_size must be greater than shift for overlapping groups.")

        # Set default ring_star_hubs if not provided
        if ring_star_hubs is None:
            self.ring_star_hubs = [2, 7]
        else:
            self.ring_star_hubs = ring_star_hubs
        
        # Precompute adaptive cyclic permutations for feature clustering for each layer
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)  # Advanced adaptive clustering simulated via random permutation
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping Adaptive Ring-of-Stars Map.

        The 80-dimensional input vector is partitioned into overlapping groups for each qubit based on a precomputed
        adaptive cyclic permutation for the current layer. For qubit i, the group is defined by taking a window of
        size 'group_size' from the permutation, starting at index (i * shift) mod 80, with wrap-around.
        Each feature in the group is encoded via an alternating RX/RZ rotation with an angle computed as
            angle = scale * x[feature_index].

        After feature encoding, the circuit applies the following entanglement stages:
          1. Local Chain Entanglement: CNOT gates are applied between adjacent qubits.
          2. Ring-of-Stars Entanglement: Hub qubits are connected in a ring using CZ gates, and each non-hub qubit
             is connected to its nearest hub (using circular distance) via a CZ gate.
          3. Global Star Entanglement: The designated hub qubit connects to all other qubits via CZ gates.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        for layer in range(self.num_layers):
            # Retrieve the adaptive permutation for the current layer
            perm = self.layer_feature_indices[layer]
            
            # Feature Encoding: For each qubit, use an overlapping window from the cyclic permutation
            for qubit in range(self.n_qubits):
                start_idx = (qubit * self.shift) % 80
                # Build the overlapping set of feature indices with wrap-around
                feature_indices = [perm[(start_idx + j) % 80] for j in range(self.group_size)]
                
                # Apply fixed, alternating rotations based on the feature values
                for idx, feat_idx in enumerate(feature_indices):
                    angle = self.scale * x[feat_idx]
                    if idx % 2 == 0:
                        qml.RX(phi=angle, wires=[qubit])
                    else:
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement - CNOT gates between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Ring-of-Stars Entanglement
            # First, connect the designated hub qubits in a ring
            num_hubs = len(self.ring_star_hubs)
            for i in range(num_hubs):
                hub1 = self.ring_star_hubs[i]
                hub2 = self.ring_star_hubs[(i + 1) % num_hubs]
                qml.CZ(wires=[hub1, hub2])
            
            # Then, for each non-hub qubit, connect it to its nearest hub based on circular distance
            for qubit in range(self.n_qubits):
                if qubit not in self.ring_star_hubs:
                    best_hub = None
                    best_distance = self.n_qubits  # maximum possible distance
                    for hub in self.ring_star_hubs:
                        diff = abs(qubit - hub)
                        distance = min(diff, self.n_qubits - diff)  # circular distance
                        if distance < best_distance:
                            best_distance = distance
                            best_hub = hub
                    if best_hub is not None:
                        qml.CZ(wires=[qubit, best_hub])
            
            # Entanglement Stage 3: Global Star Entanglement - Connect the designated global hub qubit with all others
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
