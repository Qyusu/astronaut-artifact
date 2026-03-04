import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicAlternatingBipartiteFeatureMapWithMidCircuitGlobalDiffusion(BaseFeatureMap):
    """
    Cyclic Alternating Bipartite Feature Map with Mid-Circuit Global Diffusion

    This feature map encodes an 80-dimensional PCA-reduced input vector into a quantum state using 8 layers on a 10-qubit system.
    Each layer processes 10 features and applies dual rotations in an alternating order based on the layer index:
      - For even-indexed layers: apply RY followed by RZ rotations with angles π*x.
      - For odd-indexed layers: apply RZ followed by RY rotations with angles π*x.
    After the rotations in each layer, a local bipartite entanglement block is applied using controlled-Z (CZ) gates.
    The local entanglement partitions the qubits into two sets defined cyclically:
      A(l) = { (l + i) mod 10 for i in 0,...,4 } and B(l) = {0,...,9} \ A(l).
    After processing the first 4 layers (layers 0-3), an intermediate global all-to-all CZ entanglement block is applied.
    Finally, after all 8 layers have been processed, a final global all-to-all CZ entanglement block is applied.
    """
    
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Cyclic Alternating Bipartite Feature Map with Mid-Circuit Global Diffusion.

        Args:
            n_qubits (int): Number of qubits to use (default is 10). The input dimension must be a multiple of n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.
        
        The input x is expected to be an 80-dimensional NumPy array with values normalized to [0, 1].
        It is partitioned into 8 layers, each encoding n_qubits (10) features. For each layer l:
          - If l is even, apply RY followed by RZ rotations with angle = π * x for each qubit.
          - If l is odd, apply RZ followed by RY rotations with angle = π * x for each qubit.
          - Apply a local bipartite entanglement block using CZ gates between qubits in group A(l) and group B(l),
            where A(l) = {(l + i) mod 10 for i in 0,...,4} and B(l) = {0,1,...,9} \ A(l).
        After processing layers 0-3, a mid-circuit global all-to-all CZ entanglement block is applied.
        Finally, after all layers have been processed, a final global all-to-all CZ entanglement block is applied.
        
        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Ensure the input dimension is compatible with the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not a multiple of the number of qubits ({self.n_qubits}).")

        n_layers: int = len(x) // self.n_qubits

        for layer in range(n_layers):
            start_idx: int = layer * self.n_qubits
            
            # Apply dual rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index: int = start_idx + qubit
                angle: float = np.pi * x[feature_index]
                if layer % 2 == 0:
                    # Even layer: RY then RZ
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # Odd layer: RZ then RY
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
            
            # Local bipartite entanglement block
            # Define Group A(l): cyclically shifted set of 5 qubits
            group_A = [ (layer + i) % self.n_qubits for i in range(5) ]
            # Define Group B(l): remaining qubits
            group_B = [q for q in range(self.n_qubits) if q not in group_A]
            
            # Apply CZ gates between every qubit in group A and every qubit in group B
            for a in group_A:
                for b in group_B:
                    qml.CZ(wires=[a, b])
            
            # After the first four layers, apply an intermediate global all-to-all CZ entanglement block
            if layer == 3:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
        
        # Apply the final global all-to-all CZ entanglement block
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
