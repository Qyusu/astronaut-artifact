import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridLayeredBipartiteGlobalDiffusionFeatureMap(BaseFeatureMap):
    """
    Hybrid Layered and Bipartite Global Diffusion Feature Map

    This feature map encodes 80-dimensional PCA-reduced MNIST data into a quantum state using data reuploading
    across 8 layers on a 10-qubit system. In each layer, 10 features are encoded onto the qubits via a dual rotation:
      - First, an RY rotation with angle π*x is applied to each qubit.
      - Immediately following, an RZ rotation with the same angle is applied.
    Within the layer, a bipartite entanglement is created by partitioning the 10 qubits into two groups using a cyclic shift
    (ensuring that the grouping boundary shifts from one layer to the next), and CZ gates are applied between every qubit in
    the first group and every qubit in the second group. After processing all layers, a final global all-to-all entanglement
    block is executed via CZ gates between every unique pair of qubits. The circuit concludes with a global fixed RY rotation
    of π/4 on all qubits to diffusely homogenize phase information and enhance interference effects.
    """
    
    def __init__(self, n_qubits: int = 10, final_ry_angle: float = np.pi/4) -> None:
        """
        Initialize the Hybrid Layered and Bipartite Global Diffusion Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10). The input dimension must be a multiple of n_qubits.
            final_ry_angle (float): The rotation angle for the final global RY diffusion gate (default is π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.final_ry_angle: float = final_ry_angle

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hybrid Layered and Bipartite Global Diffusion Feature Map.

        The input x is expected to be an 80-dimensional NumPy array with values normalized to [0, 1].
        The circuit is structured as follows:
          1. The input is partitioned into layers, each containing n_qubits features.
          2. For each layer:
             - Each qubit is encoded with a dual rotation: first an RY rotation, then an RZ rotation, with rotation angles equal
               to π times the corresponding feature value.
             - The 10 qubits are partitioned into two groups via a cyclic shift based on the layer index.
               For instance, for layer 0, Group A = {0, 1, 2, 3, 4} and Group B = {5, 6, 7, 8, 9}.
               For layer 1, the grouping shifts cyclically: Group A = {1, 2, 3, 4, 5} and Group B = {6, 7, 8, 9, 0}, and so on.
             - CZ gates are applied between every qubit in Group A and every qubit in Group B.
          3. After all layers are processed, a global all-to-all entanglement block is applied using CZ gates 
             between every pair of qubits.
          4. Finally, a fixed global RY rotation with angle final_ry_angle (π/4 by default) is applied to all qubits.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not a multiple of n_qubits ({self.n_qubits}).")

        n_layers: int = len(x) // self.n_qubits

        # Process each layer
        for layer in range(n_layers):
            # Dual rotation encoding: RY followed by RZ for each qubit using the corresponding feature value
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

            # Determine bipartite grouping with cyclic shift based on the current layer
            # For a 10-qubit system, we divide into two groups of 5 qubits each.
            shift: int = layer % self.n_qubits
            group_size: int = self.n_qubits // 2
            group_A = [(shift + i) % self.n_qubits for i in range(group_size)]
            group_B = [q for q in range(self.n_qubits) if q not in group_A]

            # Apply CZ gates between every qubit in group_A and every qubit in group_B
            for i in group_A:
                for j in group_B:
                    qml.CZ(wires=[i, j])

        # Apply final global all-to-all entanglement using CZ gates between every unique pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Apply a global fixed RY rotation (global diffusion) to every qubit
        for qubit in range(self.n_qubits):
            qml.RY(phi=self.final_ry_angle, wires=[qubit])
