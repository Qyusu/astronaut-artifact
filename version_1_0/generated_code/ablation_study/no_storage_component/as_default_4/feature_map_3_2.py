import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


# Additional imports can be added here if needed


class HybridMultiGroupReUploadingFeatureMapWithCrossGroupLinearCombinations(BaseFeatureMap):
    """
    Hybrid Multi–Group Re–Uploading Feature Map with Cross–Group Linear Combinations

    This feature map implements a hybrid re–uploading architecture that uses cross–group linear combinations
    for encoding an 80-dimensional PCA–reduced feature vector. The procedure is as follows:

      1. The 80 features are first normalized and reordered via a stratification function so that they are partitioned
         into 4 composite groups (layers), each containing 20 features. (While the idea description mentions 8 groups,
         using 4 groups of 20 features each is consistent with an 80-dimensional input when two features per qubit are
         required for the linear combination.)

      2. Within each composite group (layer), the 20 features are further divided into 10 pairs. For each of the 10 qubits,
         a rotation angle is computed as a fixed linear combination of the paired features. Specifically, for qubit q:
             angle = scaling * (w1[g] * x^(g)[2q] + w2[g] * x^(g)[2q+1])
         where g is the group index (0-indexed), and the weights (w1 and w2) are fixed non–trainable constants (default 0.5).

      3. The rotation applied depends on the group: for groups with an odd number in 1-indexing (i.e. group indices 0, 2, ... in 0-indexing),
         an R_z rotation is applied; for even-numbered groups (group indices 1, 3 in 0-indexing), an R_x rotation is applied.

      4. After the rotations for each group, a compound entanglement block E_ext is applied. This block is composed of:
           - A local entanglement stage (E_local): a ring of CZ gates connecting adjacent qubits (with wrap–around).
           - A hybrid entanglement stage (E_hybrid): CZ connections between qubits q and (q+5) mod n_qubits.
           - An extended entanglement stage (E_extended): CZ connections between qubits q and (q+3) mod n_qubits.

      5. Once all groups have been re–uploaded sequentially, a final global entanglement layer (E_global) is applied,
         which connects every pair of qubits via CZ gates.

    The overall circuit implements:
      Φ(x) = E_global ∏_{g=1}^{4} { E_ext [ ⨂_{q=1}^{10} R_{α(g)} ( π (w_{1,g} * x^(g)_{2q-1} + w_{2,g} * x^(g)_{2q}) ) ] } |0⟩^(⊗10)
    where α(g) = R_z for odd groups (in 1-indexing) and R_x for even groups.

    Note: In this implementation, groups are 0-indexed so that group 0 and 2 (corresponding to 1st and 3rd groups in 1-indexing) use R_z,
          while groups 1 and 3 use R_x.
    """

    def __init__(self, n_qubits: int = 10, composite_layers: int = 4, scaling: float = np.pi,
                 weights1: Optional[List[float]] = None, weights2: Optional[List[float]] = None) -> None:
        """
        Initialize the Hybrid Multi–Group Re–Uploading Feature Map with Cross–Group Linear Combinations.

        Args:
            n_qubits (int): Number of qubits to be used. Default is 10.
            composite_layers (int): Number of composite groups/layers. Each layer uses 20 features (2 per qubit).
                                    Default is 4, which gives 4*20 = 80 features.
            scaling (float): Fixed non–trainable scaling constant for rotation angles. Default is π.
            weights1 (Optional[List[float]]): List of weights for the first feature in the linear combination for each layer.
                                              Default is None, and will be set to [0.5,...,0.5].
            weights2 (Optional[List[float]]): List of weights for the second feature in the linear combination for each layer.
                                              Default is None, and will be set to [0.5,...,0.5].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.composite_layers: int = composite_layers
        self.scaling: float = scaling

        # Set default weights if none are provided
        if weights1 is None:
            self.weights1 = [0.5] * composite_layers
        else:
            if len(weights1) != composite_layers:
                raise ValueError(f"weights1 must have length {composite_layers}")
            self.weights1 = weights1

        if weights2 is None:
            self.weights2 = [0.5] * composite_layers
        else:
            if len(weights2) != composite_layers:
                raise ValueError(f"weights2 must have length {composite_layers}")
            self.weights2 = weights2

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Multi–Group Re–Uploading Feature Map with Cross–Group Linear Combinations.

        The input vector x is expected to have a length of composite_layers * 20 (i.e., 80 for default parameters).
        It is partitioned into composite layers, each providing 20 features that form 10 pairs; each pair is linearly combined
        with fixed weights and then used as the rotation angle (multiplied by π) for a single qubit.

        The rotation gate applied in each layer depends on the layer index:
          - For layers with an even index (0, 2, … corresponding to odd-numbered layers in 1-indexing), R_z is used.
          - For layers with an odd index (1, 3, … corresponding to even-numbered layers in 1-indexing), R_x is used.

        After applying the rotations for a layer, a compound entanglement block is applied, which comprises local, hybrid,
        and extended entanglement stages. Finally, a global all–to–all entanglement layer is applied at the end.

        Args:
            x (np.ndarray): Input feature vector of shape (composite_layers * 20,). For default parameters, shape is (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = self.composite_layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each composite layer
        for layer in range(self.composite_layers):
            base_index = layer * 20
            for qubit in range(self.n_qubits):
                # Each qubit gets a pair of features from the composite layer
                feature1 = float(x[base_index + 2 * qubit])
                feature2 = float(x[base_index + 2 * qubit + 1])
                angle = self.scaling * (self.weights1[layer] * feature1 + self.weights2[layer] * feature2)

                # Determine the rotation gate based on the layer index
                # In 0-indexing: even layers (0, 2, ...) correspond to odd-numbered layers in 1-indexing => use R_z
                # and odd layers (1, 3, ...) correspond to even-numbered layers in 1-indexing => use R_x.
                if layer % 2 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

            # Apply the compound entanglement block after rotations of this layer
            self._apply_compound_entanglement()

        # Apply final global entanglement: all-to-all CZ connections
        self._apply_global_entanglement()

    def _apply_compound_entanglement(self) -> None:
        """
        Apply the compound entanglement block E_ext, consisting of three stages:
          1. E_local: A ring of CZ gates connecting adjacent qubits (with wrap-around).
          2. E_hybrid: CZ connections between qubits q and (q + n_qubits/2) mod n_qubits.
          3. E_extended: CZ connections between qubits q and (q + 3) mod n_qubits.
        """
        # E_local: Ring of CZ gates (neighbors with wrap-around)
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # E_hybrid: Connect each qubit with its partner (q and (q + n_qubits//2) mod n_qubits)
        half = self.n_qubits // 2
        for qubit in range(half):
            partner = (qubit + half) % self.n_qubits
            qml.CZ(wires=[qubit, partner])

        # E_extended: Connect qubits in a (q + 3) mod n_qubits pattern (avoid duplicate connections)
        for qubit in range(self.n_qubits):
            partner = (qubit + 3) % self.n_qubits
            # To avoid applying the same gate twice, only apply if partner > qubit
            if partner > qubit:
                qml.CZ(wires=[qubit, partner])

    def _apply_global_entanglement(self) -> None:
        """
        Apply a global entanglement block using an all-to-all CZ gate structure.
        A CZ gate is applied between every pair of distinct qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
