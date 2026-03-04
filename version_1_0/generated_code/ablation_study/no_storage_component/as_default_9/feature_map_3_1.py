import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingDualRotationWithIntermediateGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Alternating Dual-Rotation with Intermediate Global Entanglement Feature Map

    This feature map encodes an 80-dimensional PCA-reduced MNIST input by partitioning it into 8 layers,
    each containing 10 features mapped onto a 10-qubit system. For each layer l:
      - If l is even, each qubit undergoes an RY rotation (angle = π · x) followed by an RZ rotation (angle = π · x).
      - If l is odd, the order is reversed: RZ is applied first followed by RY, with the same π scaling.
    Immediately after the rotations in each layer, a local all-to-all entanglement block is applied using
    controlled-Z (CZ) gates between every unique pair of qubits. After processing the first 4 layers (layers 0-3),
    an intermediate global entanglement block (an all-to-all CZ block across the 10 qubits) is applied to
    further diffuse phase information across layers. Finally, after all 8 layers have been processed,
    a final global all-to-all CZ block is applied to consolidate inter-qubit correlations.

    The entire unitary, U(x), is given by:
      U(x) = \Bigl[\prod_{l=0}^{3} (E_{local}(l) \cdot U_{layer}(l))\Bigr] \cdot E_{global}^{mid} \cdot \Bigl[\prod_{l=4}^{7} (E_{local}(l) \cdot U_{layer}(l))\Bigr] \cdot E_{global}^{final},
    where for each layer l:
      U_{layer}(l)= \begin{cases}
         \bigotimes_{j=0}^{9} R_Y(\pi\,x_{10l+j})\,R_Z(\pi\,x_{10l+j}), & \text{if } l \text{ is even},\\[1mm]
         \bigotimes_{j=0}^{9} R_Z(\pi\,x_{10l+j})\,R_Y(\pi\,x_{10l+j}), & \text{if } l \text{ is odd},
      \end{cases}
      E_{local}(l)= \prod_{0 \le i < j \le 9} CZ_{ij}, \quad
      E_{global}^{mid} = \prod_{0 \le i < j \le 9} CZ_{ij}, \quad
      E_{global}^{final} = \prod_{0 \le i < j \le 9} CZ_{ij}.
    """
    
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Alternating Dual-Rotation with Intermediate Global Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits to use. Default is 10. The input dimension is assumed to be a multiple of n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Alternating Dual-Rotation with Intermediate Global Entanglement Feature Map.

        The input x is expected to be an 80-dimensional NumPy array with values normalized to [0, 1].
        It is partitioned into layers, each consisting of n_qubits (10) features. 
        For each layer:
          - Even-indexed layers (l even): apply RY followed by RZ rotations on each qubit.
          - Odd-indexed layers (l odd): apply RZ followed by RY rotations on each qubit.
          - A local all-to-all entanglement block (using CZ gates between every pair of qubits) is applied right after the rotations.
        After processing the first 4 layers, an intermediate global all-to-all CZ entanglement block is applied.
        After processing all layers, a final global all-to-all CZ entanglement block is applied.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} must be a multiple of the number of qubits ({self.n_qubits}).")

        n_layers: int = len(x) // self.n_qubits

        for layer in range(n_layers):
            # Determine start index for the current layer
            start_idx: int = layer * self.n_qubits
            
            # Apply alternating dual rotations based on layer index
            for qubit in range(self.n_qubits):
                feature_index: int = start_idx + qubit
                angle: float = np.pi * x[feature_index]
                if layer % 2 == 0:
                    # Even-indexed layer: RY then RZ
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # Odd-indexed layer: RZ then RY
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
            
            # Apply local all-to-all entanglement block (intra-layer)
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
            
            # After the 4th layer (layer index 3), apply an intermediate global all-to-all CZ entanglement block
            if layer == 3:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])

        # After completing all layers, apply the final global all-to-all CZ entanglement block
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
