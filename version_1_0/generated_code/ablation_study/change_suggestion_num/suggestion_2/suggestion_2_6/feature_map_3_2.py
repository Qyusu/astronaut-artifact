import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Hybrid Local Circular and Sparse Global Entanglement Map feature map.

    This design partitions an 80-dimensional PCA-reduced input into 8 blocks (layers) of features. For each layer,
    each qubit is encoded with two sequential rotations (RZ then RX) whose angles are computed as π times the
    corresponding feature value scaled by a layer-specific PCA-derived constant. Then, a local entanglement stage
    is applied using ControlledPhaseShift gates arranged in a circular (ring) topology, where every qubit is
    connected to its neighbor (with the last qubit connected back to the first).

    After the fourth layer, a sparse global entanglement stage is inserted. In the default (static) mode, this stage
    applies a fixed set of qubit pairings, e.g. for a 10-qubit system the pairs (1,6), (3,8) and (5,10) in 1-indexed
    notation (i.e. (0,5), (2,7) and (4,9) in 0-indexed form) are used. Optionally, dynamic selection can be enabled
    so that each of these entangling gates is applied only if the absolute difference between the corresponding
    feature values (from the fourth layer) exceeds a preset threshold. This mechanism is intended to mimic a
    pre-analysis using inter-feature covariance metrics to retain only the most informative global correlations.
    
    Note: The overall circuit is designed to work with 8*n_qubits features. In our case, with a 10-qubit simulator,
          the input is expected to have 80 features.
    """

    def __init__(
        self,
        n_qubits: int,
        scaling_factors: list[float] = None,
        local_entangle_phase: float = np.pi / 4,
        global_entangle_phase: float = np.pi / 4,
        use_dynamic_global: bool = False,
        global_threshold: float = 0.3
    ) -> None:
        """
        Initialize the Hybrid Local Circular and Sparse Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, 8 * n_qubits features are expected.
            scaling_factors (list[float], optional): List of 8 layer-specific PCA scaling factors. Defaults to ones.
            local_entangle_phase (float, optional): Phase angle for local circular entanglement. Defaults to π/4.
            global_entangle_phase (float, optional): Phase angle for sparse global entanglement. Defaults to π/4.
            use_dynamic_global (bool, optional): If True, dynamically select global entanglement pairs based on a threshold. Defaults to False.
            global_threshold (float, optional): Threshold for dynamic selection of global entanglement pairs. Defaults to 0.3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        if scaling_factors is None:
            scaling_factors = np.ones(8)
        else:
            if len(scaling_factors) != 8:
                raise ValueError("scaling_factors must be a list of length 8.")
            scaling_factors = np.array(scaling_factors)
        self.scaling_factors: np.ndarray = scaling_factors

        self.local_entangle_phase: float = local_entangle_phase
        self.global_entangle_phase: float = global_entangle_phase
        self.use_dynamic_global: bool = use_dynamic_global
        self.global_threshold: float = global_threshold

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Local Circular and Sparse Global Entanglement feature map.

        The input x is expected to have 8 * n_qubits features. For each of the 8 layers, the corresponding block of features
        is encoded on the qubits using RZ and RX rotations. Afterwards, local circular entanglement is generated via
        ControlledPhaseShift gates arranged in a ring topology. After the fourth layer, a sparse global entanglement stage
        is applied (with optional dynamic selection based on the input features).

        Args:
            x (np.ndarray): Input feature vector with shape (8 * n_qubits,).
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(
                f"Input must have {expected_features} features, but got {x.shape[0]}"
            )

        # Process each of the 8 layers
        for layer in range(8):
            block_start = layer * self.n_qubits
            # Encode features into rotations for each qubit
            for qubit in range(self.n_qubits):
                angle = np.pi * self.scaling_factors[layer] * x[block_start + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply local circular entanglement for this layer
            self._apply_local_circular_entanglement()
            
            # After the fourth layer (layer index 3), apply the sparse global entanglement stage
            if layer == 3:
                # Extract the block of features from the fourth layer for potential dynamic selection
                block_features = x[block_start:block_start + self.n_qubits]
                self._apply_sparse_global_entanglement(block_features)

    def _apply_local_circular_entanglement(self) -> None:
        """
        Apply local circular (ring) entanglement using ControlledPhaseShift gates.

        Each qubit is paired with its neighbor in a ring topology (i.e., qubit j entangles with qubit (j+1) mod n_qubits).
        """
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.local_entangle_phase, wires=[qubit, next_qubit])

    def _apply_sparse_global_entanglement(self, block: np.ndarray) -> None:
        """
        Apply sparse global entanglement after the fourth layer.

        A fixed set of qubit pairings is used to capture long-range correlations. For a 10-qubit system, the default
        pairs (in 0-indexed notation) are (0,5), (2,7), and (4,9), corresponding to the example (1,6), (3,8), and (5,10) gates
        in 1-indexed notation. If dynamic selection is enabled, each gate is applied only if the absolute difference
        between the corresponding feature values from the fourth layer exceeds the global_threshold.

        Args:
            block (np.ndarray): The block of features from the fourth layer (shape: (n_qubits,)).
        """
        half = self.n_qubits // 2
        default_pairs = []
        # For sparse entanglement, select pairs from the first half and second half using an even-index rule
        for i in range(half):
            if i % 2 == 0:
                default_pairs.append((i, i + half))

        for a, b in default_pairs:
            if self.use_dynamic_global:
                if abs(block[a] - block[b]) > self.global_threshold:
                    qml.ControlledPhaseShift(phi=self.global_entangle_phase, wires=[a, b])
            else:
                qml.ControlledPhaseShift(phi=self.global_entangle_phase, wires=[a, b])
