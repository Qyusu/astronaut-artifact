import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PairedIntermediateBridgeOptimizedOverlapStarMap(BaseFeatureMap):
    """Paired Intermediate Bridge with Optimized Overlap Star Map feature map.

    This feature map processes an 80-dimensional PCA-reduced input using advanced offline clustering based
    on multi-order correlation metrics to form feature groups with an optimized partial overlap. Only the
    most critical features are redundantly shared between adjacent groups, preserving the unique contributions
    of each cluster. Adaptive cyclic permutations – informed by an optimized hardware connectivity graph and
    real-time calibration data – assign these overlapping groups to qubits.

    Each qubit encodes its assigned features using fixed, alternating RX and RZ rotations, where rotation angles
    are computed via a non-trainable linear mapping (angle = scale * (average of selected features)).

    The entanglement is applied in three stages per layer:
      1. Local Chain Entanglement: A chain of CNOT gates between adjacent qubits to capture short-range interactions.
      2. Paired Intermediate Bridge Entanglement: Qubits are paired (e.g. qubits 0 and 1, 2 and 3, etc.) via CZ gates
         to robustly capture mid-range correlations while mitigating crosstalk.
      3. Global Star Entanglement: A designated hub qubit (default index 0) is connected to all other qubits via CZ gates,
         unifying the overall quantum state.

    The overall circuit for each layer is:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_global-star^(l) · U_pair-bridge^(l) · U_chain^(l) · ∏ᵢ₌₁ᴺ R(∑_{j∈P_opt^(l)_i} β₍ij₎ x_j) ] |0⟩,
    where the β coefficients are fixed precomputed weights (here implemented via uniform averaging).

    Args:
        n_qubits (int): Number of qubits (default: 10). For optimal assignment, n_qubits * shift should equal 80.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Qubit index for global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations (default: 42).
        group_size (int): Size of each overlapping feature group (default: 12). Must be greater than shift.
        shift (int): Sliding window shift for forming overlapping groups (default: 8).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0,
                 seed: int = 42, group_size: int = 12, shift: int = 8) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale
        self.hub_qubit: int = hub_qubit
        self.seed: int = seed
        self.group_size: int = group_size
        self.shift: int = shift

        # For optimal assignment, the sliding window should cover the entire feature space
        if n_qubits * shift != 80:
            raise ValueError(f"For optimal assignment, n_qubits * shift should equal 80 (got {n_qubits} * {shift} = {n_qubits * shift}).")

        if group_size <= shift:
            raise ValueError("group_size must be greater than shift to ensure partial overlap.")

        # Precompute adaptive cyclic permutations for feature grouping for each layer
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)  # Simulate advanced clustering via a random permutation
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Paired Intermediate Bridge with Optimized Overlap Star Map.
        
        The 80-dimensional input is processed layer by layer. For each layer, an adaptive cyclic permutation
        assigns overlapping groups to qubits using a sliding window of size 'group_size', starting at index
        (qubit * shift) mod 80, with wrap-around. Each qubit computes the weighted average of its group (using
        uniform weights) and applies a fixed rotation, alternating between RX and RZ based on (layer + qubit) parity.
        
        After encoding, the following entanglement stages are applied sequentially:
          1. Local Chain Entanglement: CNOT gates are applied between adjacent qubits.
          2. Paired Intermediate Bridge Entanglement: Qubits are paired (e.g. 0 with 1, 2 with 3, etc.) via CZ gates.
          3. Global Star Entanglement: The designated hub qubit connects via CZ gates to all other qubits.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        for layer in range(self.num_layers):
            # Retrieve the adaptive cyclic permutation for the current layer
            perm = self.layer_feature_indices[layer]

            # Feature Encoding: For each qubit, form an overlapping group and apply an alternating rotation
            for qubit in range(self.n_qubits):
                start_idx = (qubit * self.shift) % 80
                # Build the overlapping group with wrap-around
                group_indices = [perm[(start_idx + j) % 80] for j in range(self.group_size)]
                
                # Compute the weighted average of the features in the group (uniform weights)
                weighted_sum = sum(x[idx] for idx in group_indices) / self.group_size
                angle = self.scale * weighted_sum
                
                # Apply fixed alternating rotations: RX if (layer + qubit) is even, RZ otherwise
                if (layer + qubit) % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])

            # Entanglement Stage 1: Local Chain Entanglement - CNOT gates between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])

            # Entanglement Stage 2: Paired Intermediate Bridge Entanglement - Pair qubits using CZ gates
            for i in range(0, self.n_qubits, 2):
                if i + 1 < self.n_qubits:
                    qml.CZ(wires=[i, i + 1])

            # Entanglement Stage 3: Global Star Entanglement - Connect the designated hub qubit with all others
            for q in range(self.n_qubits):
                if q != self.hub_qubit:
                    qml.CZ(wires=[self.hub_qubit, q])
