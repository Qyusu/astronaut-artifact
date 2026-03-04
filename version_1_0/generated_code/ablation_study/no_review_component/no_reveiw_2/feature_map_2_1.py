import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class HierarchicalInterleavedPauliFeatureMap(BaseFeatureMap):
    """Hierarchical Interleaved Pauli with Layered Entanglement feature map.

    This feature map implements a hierarchical encoding of an 80-dimensional input vector by:
      1. Dividing the input into 4 subsets, each of 20 features.
      2. For each subset, applying a sequence of Pauli rotations (cycling through RX, RY, and RZ)
         on qubits. The rotation angle is given by π times the corresponding feature value.
      3. Next, a local entanglement layer is applied using ring-structured CNOT gates on clusters of qubits
         (default group size is 5). 
      4. Finally, a global entanglement layer is implemented using a complete set of controlled-Z (CZ)
         gates between every pair of qubits.

    This implementation is independent of the number of qubits, though it is designed to run on a 10-qubit simulator.
    
    Hyperparameters:
        n_qubits (int): Number of qubits in the circuit.
        group_size (int): Number of qubits in each local entanglement group. Default is 5.
    """

    def __init__(self, n_qubits: int, group_size: int = 5) -> None:
        """Initialize the HierarchicalInterleavedPauliFeatureMap.

        Args:
            n_qubits (int): Number of qubits.
            group_size (int, optional): Size of each qubit cluster for local entanglement. Defaults to 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.group_size: int = group_size
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Hierarchical Interleaved Pauli with Layered Entanglement feature map.

        The 80-dimensional input (assumed normalized to [0.0, 1.0]) is divided into 4 subsets of 20 features each.
        For each subset, a series of Pauli rotation gates (cycling through RX, RY, and RZ) are applied on qubits.
        This is followed by a local entanglement layer (ring of CNOT gates within clusters) and then a global
        entanglement layer (complete CZ connectivity among qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Number of subsets and features per subset are fixed
        n_subsets: int = 4
        features_per_subset: int = 20
        
        # ----------- Encoding Stage: Pauli Rotation Layers ------------
        # For each of the 4 subsets, apply rotations using a cyclic sequence of Rx, Ry, and Rz.
        for l in range(n_subsets):
            subset_start: int = l * features_per_subset
            # Iterate over all features within the subset
            for r in range(features_per_subset):
                feature_index: int = subset_start + r
                angle: float = np.pi * x[feature_index]
                # Map the feature to a qubit wire in a cyclic (round-robin) fashion
                wire: int = r % self.n_qubits
                
                # Cyclically choose the rotation gate based on the feature index
                if r % 3 == 0:
                    qml.RX(phi=angle, wires=[wire])
                elif r % 3 == 1:
                    qml.RY(phi=angle, wires=[wire])
                else:  # r % 3 == 2
                    qml.RZ(phi=angle, wires=[wire])
        
        # -------------- Local Entanglement Layer ----------------
        # Group qubits into clusters (of size defined by self.group_size) and apply a ring of CNOT gates in each group
        wires = list(range(self.n_qubits))
        for i in range(0, self.n_qubits, self.group_size):
            group = wires[i:i + self.group_size]
            # Only apply the ring if there is more than one qubit in the group
            if len(group) > 1:
                for j in range(len(group)):
                    control_wire = group[j]
                    target_wire = group[(j + 1) % len(group)]
                    qml.CNOT(wires=[control_wire, target_wire])
        
        # -------------- Global Entanglement Layer ----------------
        # Apply a complete set of Controlled-Z gates between every pair of distinct qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
