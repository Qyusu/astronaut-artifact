import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Quantum feature map implementing Tiered Block Encoding with Targeted Subgroup Entanglement.

    In this design, the 80-dimensional input (for a 10-qubit system) is partitioned so that each qubit is
    assigned 8 features. These 8 features are split into two sequential blocks of 4 rotations.

    For each qubit i:
      E_i^(1) = ∏_{j=1}^{4} R_{axis(j)}(π * x_{8*i+j}) encodes the first block (using alternating Rz and Rx
                 gates, starting with Rz),
      U_hybrid = U_local^(ring) · U_global^(CZ) is then applied, where the local entanglement is
                 realized by nearest-neighbor CZ gates in a ring topology, followed by a complete graph of CZ
                 gates over all qubits to introduce global correlations.
      U_subgroup applies targeted subgroup entanglement by partitioning the 10 qubits into 2 groups of 5 qubits
                 and applying complete entanglement within each subgroup.
      E_i^(2) = ∏_{j=5}^{8} R_{axis(j)}(π * x_{8*i+j}) encodes the second block (using alternating Rx and Rz
                 gates, starting with Rx),
      U_global_final is a final complete global entanglement layer applied over all qubits.

    The overall circuit is given by:

      |Φ(x)⟩ = U_global_final · U_subgroup · [⊗_{i=1}^{n} E_i^(2)] · U_hybrid · [⊗_{i=1}^{n} E_i^(1)] |0⟩^{⊗n}

    where n = 10 (for an 80-dimensional input). The rotation angles are fixed and defined as π times
    the corresponding feature value, scaled by a factor (rotation_scale), with no trainable parameters.
    """
    def __init__(self, n_qubits: int, rotation_scale: float = 1.0) -> None:
        """Initialize the Tiered Block Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            rotation_scale (float, optional): Scaling factor for rotation angles (multiplies π * feature_value).
                                              Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.features_per_qubit: int = 8  # Each qubit is encoded with 8 features
        self.input_dim: int = self.n_qubits * self.features_per_qubit
        self.rotation_scale: float = rotation_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Tiered Block Encoding with Targeted Subgroup Entanglement feature map.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,), e.g., (80,) for 10 qubits.
        """
        # Check input dimensionality
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.input_dim} features, got {x.shape[0]}.")

        # -----------------------------
        # First Block of Rotations E^(1) for each qubit
        # -----------------------------
        # Each qubit i is associated with features indices [8*i, 8*i+1, 8*i+2, 8*i+3]
        # Apply alternating rotations: RZ, RX, RZ, RX
        for qubit in range(self.n_qubits):
            base_idx = qubit * self.features_per_qubit
            angle = self.rotation_scale * np.pi * x[base_idx + 0]
            qml.RZ(phi=angle, wires=[qubit])
            angle = self.rotation_scale * np.pi * x[base_idx + 1]
            qml.RX(phi=angle, wires=[qubit])
            angle = self.rotation_scale * np.pi * x[base_idx + 2]
            qml.RZ(phi=angle, wires=[qubit])
            angle = self.rotation_scale * np.pi * x[base_idx + 3]
            qml.RX(phi=angle, wires=[qubit])

        # -----------------------------
        # Hybrid Entanglement Layer U_hybrid:
        #   Combines local (ring topology) and global (complete graph) CZ entanglements
        # -----------------------------
        # Local (ring) entanglement: each qubit is entangled with its nearest neighbor (wrap-around)
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Global entanglement: apply CZ gates among all pairs (complete graph)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # -----------------------------
        # Targeted Subgroup Entanglement U_subgroup:
        #   Partition the qubits into 2 groups (each of size 5) and apply complete CZ entanglement within each group
        # -----------------------------
        subgroup_size = self.n_qubits // 2  # For n_qubits=10, subgroup_size=5
        for group in range(2):
            start = group * subgroup_size
            end = start + subgroup_size
            for i in range(start, end):
                for j in range(i + 1, end):
                    qml.CZ(wires=[i, j])
        
        # -----------------------------
        # Second Block of Rotations E^(2) for each qubit
        # -----------------------------
        # Each qubit i is now encoded with features indices [8*i+4, 8*i+5, 8*i+6, 8*i+7]
        # Apply alternating rotations: RX, RZ, RX, RZ
        for qubit in range(self.n_qubits):
            base_idx = qubit * self.features_per_qubit
            angle = self.rotation_scale * np.pi * x[base_idx + 4]
            qml.RX(phi=angle, wires=[qubit])
            angle = self.rotation_scale * np.pi * x[base_idx + 5]
            qml.RZ(phi=angle, wires=[qubit])
            angle = self.rotation_scale * np.pi * x[base_idx + 6]
            qml.RX(phi=angle, wires=[qubit])
            angle = self.rotation_scale * np.pi * x[base_idx + 7]
            qml.RZ(phi=angle, wires=[qubit])
        
        # -----------------------------
        # Final Global Entanglement U_global_final:
        #   Apply a complete graph of CZ gates to merge the quantum state information across all qubits
        # -----------------------------
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
