import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class AdvancedHybridFeatureMapWithExpandedGlobalConnectivity(BaseFeatureMap):
    """Advanced Hybrid Feature Map with Expanded Global Connectivity.

    This feature map distributes 80 normalized PCA features into 8 layers using a cyclic permutation.
    For each layer l (0 ≤ l ≤ 7) and qubit j (1 ≤ j ≤ 10), the initially assigned feature is given by
        P(l, j) = (j-1)*8 + (l+1)
    (when converted to 0-indexed notation, the feature index becomes (j-1)*8 + l).

    A hybrid refinement is then applied so that in each layer the two most discriminative (here, taken as the two
    highest valued) features are reassigned to the first two qubit positions. Each qubit undergoes an RZ rotation
    followed by an RX rotation with rotation angle computed as
        angle = γ × x_feature,
    where the adaptive scaling factor γ is determined from the input statistics as
        γ = (σ(x) + range(x) + median(x) + IQR(x)) / 4,
    with σ(x) being the standard deviation, range(x) the difference between max and min, median(x) the median,
    and IQR(x) the interquartile range of the feature vector x.

    Within each layer, intra-layer entanglement is introduced via a ring of nearest-neighbor CNOT gates (with wrap-around)
    and additional next-nearest neighbor CNOT gates. To promote expanded global connectivity while moderating
    inter-layer mixing, an inter-layer entanglement block is emulated by applying two CNOT gates between layers
    (approximately connecting the first and second qubits of successive layers).

    The overall circuit unitary is defined as follows:

      Φ(x) = [∏ₗ₌₀⁷ { ( ⨂ⱼ₌₁¹⁰ [ R_Z(γ·x_{P(l,j)}) R_X(γ·x_{P(l,j)}) ] ) · Ent_intra^(l) } ] · Ent_inter

    where
      Ent_intra^(l) = (∏ⱼ₌₁⁹ CNOT(qⱼ^(l), q₍ⱼ₊₁₎^(l))) ⋅ (∏ⱼ₌₁⁸ CNOT(qⱼ^(l), q₍ⱼ₊₂₎^(l)))
      Ent_inter   approximates ∏ₗ₌₀⁶ [ CNOT(q₁^(l), q₁^(l+1)) ⋅ CNOT(q₂^(l), q₂^(l+1)) ],
    with the hybrid permutation ensuring that in each layer the features reassigned to qubits 1 and 2 are the most discriminative.

    Note: Although the design conceptually partitions the circuit into separate layers, in practice the
    circuit is executed sequentially on a fixed 10-qubit device via data reuploading.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Advanced Hybrid Feature Map with Expanded Global Connectivity.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers. The input vector length is expected to be n_qubits * n_layers
                                      (80 features by default).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Advanced Hybrid Feature Map with Expanded Global Connectivity.

        The input x must be an 80-dimensional numpy array (for 10 qubits and 8 layers).
        The adaptive scaling factor γ is computed from the standard deviation, range, median, and interquartile range
        (IQR) of x:
            γ = (σ(x) + (max(x)-min(x)) + median(x) + IQR(x)) / 4.

        For each layer l (0 to n_layers-1):
          1. The cyclic assignment initially allocates the feature for qubit j (1 ≤ j ≤ 10) as
                     feature index = (j-1)*n_layers + l
             (which corresponds to the one-indexed formula (j-1)*8 + (l+1)).
          2. A hybrid refinement reorders the 10 features so that the two highest valued features (assumed to be
             the most discriminative) are assigned to the first two qubit positions.
          3. For each qubit, an RZ rotation followed by an RX rotation is applied with angle = γ × (assigned feature).
          4. Intra-layer entanglement is then established using a nearest-neighbor ring of CNOTs (with wrap-around)
             and additional next-nearest neighbor CNOTs.
          5. For layers 0 to n_layers-2, an inter-layer entanglement block is applied to approximate connections
             between the first two qubits of consecutive layers by executing two CNOT gates.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")

        # Compute statistical measures for adaptive scaling
        std_val: float = np.std(x)
        range_val: float = np.max(x) - np.min(x)
        median_val: float = np.median(x)
        iqr_val: float = np.percentile(x, 75) - np.percentile(x, 25)
        gamma: float = (std_val + range_val + median_val + iqr_val) / 4.0

        # Process each layer sequentially
        for layer in range(self.n_layers):
            # For the current layer, collect the features based on cyclic permutation
            # Each feature for qubit j is initially assigned from index: (j-1)*n_layers + layer
            layer_features = []
            for j in range(1, self.n_qubits + 1):
                feature_idx: int = (j - 1) * self.n_layers + layer
                feature_value: float = x[feature_idx]
                # Store a tuple: (original qubit position, feature index, feature value)
                layer_features.append((j, feature_idx, feature_value))

            # Hybrid refinement: Reorder the features so that the first two qubits receive the two highest values
            # Determine the two most discriminative features (using feature value as a proxy)
            best_two = sorted(layer_features, key=lambda item: item[2], reverse=True)[:2]
            # Preserve the original cyclic order for the remaining features
            remaining = [item for item in layer_features if item not in best_two]
            remaining_sorted = sorted(remaining, key=lambda item: item[0])
            # New ordering: best two first (in descending order) followed by the rest in cyclic order
            new_order = best_two + remaining_sorted

            # Encode the features via rotations on the available qubits based on the new ordering
            for p in range(self.n_qubits):
                _, feat_idx, _ = new_order[p]
                angle: float = gamma * x[feat_idx]
                qml.RZ(phi=angle, wires=[p])
                qml.RX(phi=angle, wires=[p])

            # Intra-layer entanglement
            # Nearest-neighbor ring: CNOTs from qubit i to i+1 for i=0,...,n_qubits-2, plus wrap-around from last to first
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])

            # Next-nearest neighbor entanglement: CNOTs from qubit i to i+2 for i=0,...,n_qubits-3
            for qubit in range(self.n_qubits - 2):
                qml.CNOT(wires=[qubit, qubit + 2])

            # Moderated inter-layer entanglement: if not the final layer, simulate global connectivity by
            # connecting the first two qubits of the current layer to the corresponding positions in the next layer.
            # Due to reuploading on a fixed register, we approximate this inter-layer connection by applying
            # two fixed CNOTs.
            if layer < self.n_layers - 1:
                qml.CNOT(wires=[0, 1])
                qml.CNOT(wires=[1, 2])
