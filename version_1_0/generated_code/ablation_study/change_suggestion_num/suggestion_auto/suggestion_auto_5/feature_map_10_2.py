import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiScaleRotationSimplifiedHierarchicalGlobalConsolidationRYFeatureMap(BaseFeatureMap):
    """
    Multi-Scale Rotation with Simplified Hierarchical Global Consolidation RY Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 layers (groups) of 10 features each.
    For each layer l, a 10-qubit circuit encodes the features via RY rotations with rotation angles given by
    gamma(l) * x, where gamma(l)=π for even-numbered layers and π/2 for odd-numbered layers. After the rotations,
    the layer applies a cyclic CZ entanglement (connecting each qubit to its neighbor cyclically) and a fixed
    cross-group entanglement given by the pairing set S = {(1,6), (2,7), (3,8), (4,9), (5,10)} (in 0-indexed form:
    {(0,5), (1,6), (2,7), (3,8), (4,9)}).

    For global integration, the design specifies two consolidation stages:
      1. An intermediate entanglement stage that connects a representative qubit from each layer in a chain
         (e.g., the first qubit of each layer, denoted r(l)).
      2. A final entanglement stage where a second set of representatives (e.g., the second qubit of each layer, denoted s(l))
         are interconnected via an all-to-all CZ entanglement pattern.

    Ideally, if sufficient qubits are available, the circuit would use disjoint registers for the two sets of
    representatives. However, when executed on a 10-qubit simulator, a fallback mechanism is employed: both
    representative sets are mapped to the same available wires (using a modulo mapping) to approximate the
    intended global consolidation with a reduced number of qubits.

    Args:
        n_qubits (int): Number of qubits available. Although the design is qubit-independent, for simulation
                        on a 10-qubit device, use n_qubits = 10.
        reps (int, optional): Number of layers (groups) into which the 80 features are partitioned. Defaults to 8.
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * 10  # Expected input dimension (80 features)

        # Define fixed cross-group pairing set S in 0-indexed notation: {(0,5), (1,6), (2,7), (3,8), (4,9)}
        self.intra_group_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

        # Global consolidation: ideally, we want 2 representative qubits per layer for two separate stages.
        # If enough qubits are available (>= 16), we assign disjoint wires:
        if self.n_qubits >= 16 and (self.reps * 2) <= self.n_qubits:
            # First representative (r(l)) for intermediate chain on even-indexed wires,
            # Second representative (s(l)) for all-to-all entanglement on odd-indexed wires.
            self.rep_chain = [2 * l for l in range(self.reps)]
            self.rep_all = [2 * l + 1 for l in range(self.reps)]
        else:
            # Fallback for hardware with limited qubits (e.g., 10-qubit simulator):
            # Use a single representative per layer. Here, we map layer l to wire (l mod n_qubits).
            self.rep_chain = [l % self.n_qubits for l in range(self.reps)]
            # For the final global stage, reuse the same representatives.
            self.rep_all = self.rep_chain.copy()

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Scale Rotation with Simplified Hierarchical Global Consolidation RY Feature Map.

        The input vector x (of shape (80,)) is partitioned into 8 layers of 10 features each. For each layer:
          1. RY rotations on 10 qubits are applied with angles given by gamma(l) * x, where gamma(l)=π for even-numbered
             layers and π/2 for odd-numbered layers.
          2. A cyclic CZ entanglement connects each qubit with its neighbor (with modulo wrap-around).
          3. A fixed cross-group entanglement is applied according to the pairing set S = {(0,5), (1,6), (2,7), (3,8), (4,9)}.
        After processing all layers sequentially on the same 10-qubit register, two global consolidation stages are applied:
          a. An intermediate chain entanglement that connects the representative qubits (r(l)) from each layer in a chain.
          b. A final all-to-all CZ entanglement among the representative qubits (s(l)).

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Process each layer sequentially on the same 10-qubit register (wires 0 to 9)
        for layer in range(self.reps):
            start_idx = layer * 10
            end_idx = start_idx + 10
            layer_features = x[start_idx:end_idx]

            # Determine scaling factor gamma: π for even layers; π/2 for odd layers (layer index starts at 0)
            gamma = np.pi if (layer % 2 == 0) else (np.pi / 2)

            # 1. Apply local RY rotations for each of the 10 qubits in the layer
            for qubit in range(10):
                angle = gamma * float(layer_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Apply cyclic CZ entanglement: connect each qubit with its neighbor (with wrap-around)
            for qubit in range(10):
                next_qubit = (qubit + 1) % 10
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Apply fixed cross-group entanglement using pairing set S
            for (wire_a, wire_b) in self.intra_group_pairs:
                qml.CZ(wires=[wire_a, wire_b])

        # Global Consolidation Stage
        # a. Intermediate chain entanglement: Connect representative qubits (r(l)) from consecutive layers
        for i in range(len(self.rep_chain) - 1):
            qml.CZ(wires=[self.rep_chain[i], self.rep_chain[i + 1]])

        # b. Final global entanglement: All-to-all CZ among the representative qubits (s(l))
        for i in range(len(self.rep_all)):
            for j in range(i + 1, len(self.rep_all)):
                qml.CZ(wires=[self.rep_all[i], self.rep_all[j]])
