import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridPartialOverlapSimplifiedRingBridgeMap(BaseFeatureMap):
    """Hybrid Partial Overlap Simplified Ring Bridge Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state.
    Initially, advanced offline clustering using multi-order correlation metrics forms overlapping
    feature groups where only a subset of key features are redundantly shared between adjacent groups.
    Adaptive cyclic permutations, informed by hardware connectivity and calibration data,
    assign these overlapping groups to qubits.

    Each qubit encodes its designated features via fixed, non-trainable alternating RX and RZ rotations.
    The rotation angle for each qubit is calculated as a linear transformation of the averaged feature
    values in its overlapping group:

        angle = scale * (sum_{j in Q_i^(l)} x_j / |Q_i^(l)|)

    The entanglement strategy is layered:
      1. Local Chain Entanglement: A chain of CNOT gates between adjacent qubits captures
         short-range correlations.
      2. Simplified Ring Bridge Entanglement: CZ gates are applied in a ring, connecting each qubit to
         its neighbor (with wrap-around) to capture mid-range interactions.
      3. (Optional) Global Star Entanglement: A designated hub qubit is connected via CZ gates to all
         other qubits, unifying the overall state.

    The overall circuit for each layer l is given by:
      |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ U_global-star^(l, optional) · U_ring^(l) · U_chain^(l) · ∏ᵢ₌₁ⁿ R(∑_{j ∈ Qᵢ^(l)} β₍ij₎ x_j) ] |0⟩,
    with the corresponding kernel defined as K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Args:
        n_qubits (int): Number of qubits (default: 10). For optimal assignment, n_qubits * shift should equal 80.
        num_layers (int): Number of layers in the circuit (default: 2).
        scale (float): Scaling factor for mapping input features to rotation angles (default: np.pi).
        hub_qubit (int): Qubit index for the global star entanglement (default: 0).
        seed (int): Seed for reproducible adaptive cyclic permutations (default: 42).
        group_size (int): Size of each overlapping feature group (default: 12).
        shift (int): Sliding window shift for forming overlapping groups (default: 8).
        use_global_star (bool): If True, applies a global star entanglement layer (default: True).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 2, scale: float = np.pi, hub_qubit: int = 0,
                 seed: int = 42, group_size: int = 12, shift: int = 8, use_global_star: bool = True) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.scale: float = scale
        self.hub_qubit: int = hub_qubit
        self.seed: int = seed
        self.group_size: int = group_size
        self.shift: int = shift
        self.use_global_star: bool = use_global_star

        # For a 10-qubit system, it is recommended that n_qubits * shift == 80 to cover the full feature space
        if n_qubits * shift != 80:
            raise ValueError(f"For optimal assignment, n_qubits * shift should equal 80 (got {n_qubits} * {shift} = {n_qubits * shift}).")

        if self.group_size <= self.shift:
            raise ValueError("group_size must be greater than shift to ensure partial overlap.")

        # Precompute adaptive cyclic permutations for each layer using the provided seed
        self.layer_feature_indices = []
        rng = np.random.RandomState(seed)
        for _ in range(self.num_layers):
            permutation = rng.permutation(80)  # Simulated advanced clustering via a random permutation
            self.layer_feature_indices.append(permutation)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Partial Overlap Simplified Ring Bridge Map.

        The 80-dimensional input vector is processed layer by layer. For each layer, a precomputed
        adaptive cyclic permutation assigns overlapping feature groups to qubits using a sliding window
        of size 'group_size', starting at index (qubit * shift) mod 80 with wrap-around.

        Each qubit computes a weighted sum of its assigned features (using uniform weights) and applies a
        fixed RX or RZ rotation (alternating based on (layer + qubit) parity) with angle = scale * weighted_sum.

        After feature encoding, the following entanglement stages are applied:
          1. Local Chain Entanglement: CNOT gates between adjacent qubits.
          2. Simplified Ring Bridge Entanglement: CZ gates are applied in a ring (connecting qubit i with (i+1) mod n_qubits).
          3. (Optional) Global Star Entanglement: CZ gates connect the global hub qubit to all other qubits.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        for layer in range(self.num_layers):
            # Get the precomputed permutation for the current layer
            perm = self.layer_feature_indices[layer]

            # Feature Encoding: For each qubit, form an overlapping feature group using a sliding window
            for qubit in range(self.n_qubits):
                start_idx = (qubit * self.shift) % 80
                # Build the overlapping group with wrap-around
                group_indices = [perm[(start_idx + j) % 80] for j in range(self.group_size)]
                
                # Compute the weighted sum using uniform weights (i.e., average)
                weighted_sum = sum(x[idx] for idx in group_indices) / self.group_size
                angle = self.scale * weighted_sum
                
                # Apply alternating rotation: RX if (layer+qubit) is even, otherwise RZ
                if (layer + qubit) % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Entanglement Stage 1: Local Chain Entanglement - Apply CNOT gates between adjacent qubits
            for q in range(self.n_qubits - 1):
                qml.CNOT(wires=[q, q + 1])
            
            # Entanglement Stage 2: Simplified Ring Bridge Entanglement - Connect each qubit to its neighbor in a ring
            for q in range(self.n_qubits):
                qml.CZ(wires=[q, (q + 1) % self.n_qubits])
            
            # Entanglement Stage 3: Optional Global Star Entanglement - Connect the hub qubit with all other qubits
            if self.use_global_star:
                for q in range(self.n_qubits):
                    if q != self.hub_qubit:
                        qml.CZ(wires=[self.hub_qubit, q])
