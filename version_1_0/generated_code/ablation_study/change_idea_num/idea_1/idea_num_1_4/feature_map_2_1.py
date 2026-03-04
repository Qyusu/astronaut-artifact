import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class MixedBasisInterleavedEntanglementMap(BaseFeatureMap):
    """
    Mixed-Basis Interleaved Entanglement Map feature map.

    This feature map encodes an 80-dimensional normalized input into a quantum circuit executed on a specified number of qubits (default 10).
    The input is partitioned into 8 layers, each with 10 features. In each layer, every qubit is assigned one feature through a rotation gate and
    is subsequently entangled with other qubits using a specific entanglement strategy:
      - For odd layers (i.e., layer 1, 3, 5, ...):
            * Rotation: R_y gate with angle 2π * feature-value
            * Entanglement: Ring (cyclic) entanglement via CNOT gates connecting qubit i to qubit (i+1) mod n_qubits
      - For even layers (i.e., layer 2, 4, 6, ...):
            * Rotation: R_z gate with angle 2π * feature-value
            * Entanglement: Fully connected bipartite entanglement achieved by splitting the qubits into two groups and applying CNOT gates
              between every qubit in the first group and every qubit in the second group
            * Optionally, a fixed Toffoli gate block can be appended after the bipartite entanglement to capture higher-order tripartite correlations.

    The overall transformation is represented by the expression:

       Φ(x) = (∏[l=1 to 8] [U_ent^(l) · ⨂[j=1 to 10] R_axis(l)(2π x_(10(l-1)+j))]) |0⟩^(⊗n_qubits)

    where R_axis(l) = { R_y, if l is odd; R_z, if l is even } and the kernel is defined as

       K(x,x') = |⟨Φ(x)|Φ(x')⟩|^2.

    Hyperparameters:
      n_qubits   : Number of qubits to be used in the circuit (default = 10).
      n_layers   : Number of layers (default = 8, with 10 features per layer, i.e. 80 features total).
      add_toffoli: Boolean flag to determine if a fixed Toffoli gate block should be added after even-layer entanglement (default = False).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, add_toffoli: bool = False) -> None:
        """Initialize the MixedBasisInterleavedEntanglementMap feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            n_layers (int): Number of encoding layers. Each layer encodes 10 features. Default is 8 (total 80 features).
            add_toffoli (bool): Whether to include a fixed Toffoli gate block after even-layer entanglement. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.add_toffoli = add_toffoli
        self.features_per_layer = 10  # each layer encodes 10 features

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80-dimensional input vector is split into 8 layers, each contributing 10 features. In each layer:
          - The feature values are encoded into qubit rotations:
              * Odd layers (1-indexed): use R_y(2πx) rotations
              * Even layers (1-indexed): use R_z(2πx) rotations
          - Following the rotation encoding, an entanglement operation is applied:
              * Odd layers: Apply a ring entanglement using cyclic CNOT gates
              * Even layers: Apply a fully connected bipartite entanglement by splitting the qubits into two groups and applying CNOT gates between groups
                Optionally, a block of Toffoli gates is applied after the bipartite entanglement if add_toffoli is True.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        expected_features = self.n_layers * self.features_per_layer
        assert x.shape[0] == expected_features, (
            f"Input x must have {expected_features} features, got {x.shape[0]} instead."
        )

        for layer in range(self.n_layers):
            start_idx = layer * self.features_per_layer
            # Determine the rotation gate based on the layer number (using 1-indexing):
            # If (layer+1) is odd, use R_y; if even, use R_z.
            if (layer + 1) % 2 == 1:  # Odd layer: use R_y rotations
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=[qubit])
            else:  # Even layer: use R_z rotations
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=[qubit])

            # Apply entanglement based on the layer type
            if (layer + 1) % 2 == 1:  # Odd layer: ring (cyclic) entanglement using CNOT gates
                for i in range(self.n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
            else:  # Even layer: fully connected bipartite entanglement
                # Divide the qubits into two groups
                group1 = list(range(0, self.n_qubits // 2))
                group2 = list(range(self.n_qubits // 2, self.n_qubits))
                # Apply CNOT gates between each qubit in group1 and each qubit in group2
                for i in group1:
                    for j in group2:
                        qml.CNOT(wires=[i, j])

                # Optionally, apply a block of fixed Toffoli gates to capture higher-order correlations
                if self.add_toffoli:
                    # Apply Toffoli gates on groups of three consecutive qubits in a cyclic manner
                    for i in range(0, self.n_qubits, 3):
                        qml.Toffoli(wires=[i, (i + 1) % self.n_qubits, (i + 2) % self.n_qubits])
