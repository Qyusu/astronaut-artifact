import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class StratifiedWeightedReUploadFeatureMapWithExtendedEntanglement(BaseFeatureMap):
    """
    Stratified Weighted Re–Upload Feature Map with Extended Entanglement

    This feature map implements a stratified re–uploading of features along with an extended entanglement scheme.
    The 80 normalized PCA features are assumed to be reordered via a stratification function that interleaves
    high–variance and low–variance components so that each composite layer receives a balanced spectrum of information.

    The 80 features are partitioned into 4 composite layers (each of 20 features). Each composite layer is subdivided into two sublayers:
      - Sublayer A: Applies R_z rotations on each qubit with angles computed as π times the weighted average
        of paired features from the composite block. For qubit q in layer l, the angle is computed as:
              theta = π * (0.5 * x[l*20 + q] + 0.5 * x[l*20 + q + 10])
        followed by an extended entanglement block E_ext.

      - Sublayer B: Applies R_y rotations on each qubit using the same weighted average of the paired features,
        followed by another application of the same entanglement block.

    The extended entanglement block E_ext consists of three consecutive entanglement stages:
      1. Local entanglement (E_local): A ring of CZ gates connecting adjacent qubits (with wrap-around).
      2. Hybrid entanglement (E_hybrid): CZ connections between qubits q and (q+5) mod n_qubits.
      3. Extended entanglement (E_extended): CZ connections between qubits q and (q+3) mod n_qubits.

    After processing all 4 composite layers, a final global entanglement stage using an all-to-all CZ gate structure is applied.

    Expected input vector dimension: 80 (for 10 qubits and 4 composite layers).
    """

    def __init__(self, n_qubits: int = 10, composite_layers: int = 4, scaling: float = np.pi) -> None:
        """
        Initialize the Stratified Weighted Re–Upload Feature Map with Extended Entanglement.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            composite_layers (int): Number of composite layers. Each layer uses 20 features. Default is 4 (for 80 features total).
            scaling (float): Fixed non-trainable scaling constant for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.composite_layers: int = composite_layers
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Stratified Weighted Re–Upload Feature Map with Extended Entanglement.

        The input vector x is expected to have a length of composite_layers * 20 (i.e., 80 for default parameters).
        For each composite layer l (l = 0, 1, 2, 3):
          - The 20 features of the layer are split into two halves.
          - Sublayer A: For each qubit q, an R_z rotation is applied with angle = scaling * (0.5*x[l*20 + q] + 0.5*x[l*20 + q + 10]).
                     This is followed by an extended entanglement block E_ext.
          - Sublayer B: For each qubit q, an R_y rotation is applied with the same weighted angle, followed by E_ext.

        After all composite layers, a final global entanglement block (all-to-all CZ gates) is applied.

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
            base = layer * 20
            # Sublayer A: Apply R_z rotations
            for qubit in range(self.n_qubits):
                # Compute weighted average of paired features
                theta = self.scaling * (0.5 * float(x[base + qubit]) + 0.5 * float(x[base + qubit + 10]))
                qml.RZ(phi=theta, wires=[qubit])
            # Apply extended entanglement block after sublayer A
            self._apply_extended_entanglement()

            # Sublayer B: Apply R_y rotations
            for qubit in range(self.n_qubits):
                theta = self.scaling * (0.5 * float(x[base + qubit]) + 0.5 * float(x[base + qubit + 10]))
                qml.RY(phi=theta, wires=[qubit])
            # Apply extended entanglement block after sublayer B
            self._apply_extended_entanglement()

        # Apply final global entanglement: all-to-all CZ connections
        self._apply_global_entanglement()

    def _apply_extended_entanglement(self) -> None:
        """
        Apply the extended entanglement block E_ext, which is the product of:
          1. E_local: a ring of CZ gates connecting adjacent qubits.
          2. E_hybrid: CZ connections between qubits q and (q+5) mod n_qubits.
          3. E_extended: CZ connections between qubits q and (q+3) mod n_qubits.
        """
        # E_local: Ring of CZ gates (neighbors with wrap-around)
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # E_hybrid: Connect each qubit with its partner (q and (q+5) mod n_qubits)
        for qubit in range(self.n_qubits // 2):
            partner = (qubit + self.n_qubits // 2) % self.n_qubits
            qml.CZ(wires=[qubit, partner])

        # E_extended: Connect qubits in a (q+3) mod n_qubits pattern (apply each connection once)
        for qubit in range(self.n_qubits):
            partner = (qubit + 3) % self.n_qubits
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
