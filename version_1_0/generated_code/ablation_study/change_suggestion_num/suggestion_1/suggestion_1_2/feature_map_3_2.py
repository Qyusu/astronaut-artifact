import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Quantum feature map implementing Hierarchical Pauli Encoding with Targeted Subgroup Entanglement.
    
    In this strategy, an 80-dimensional input is divided into 4 subsets of 20 features each.
    Each subset is further split into two mini-blocks of 10 features each. In every mini-block,
    all qubits are rotated using a cyclic selection of Pauli gates (Rx, Ry, Rz) with rotation angles
    given by π times the corresponding feature value. After the first mini-block encoding within each
    subset, a hybrid entanglement layer is applied that combines local (nearest-neighbor in a ring
    topology) and global all-to-all CZ entanglements. Once both mini-blocks in all subsets are
    processed, a targeted subgroup entanglement layer is applied by partitioning the qubits into two
    groups (for instance, groups of 5 for a 10-qubit system) and performing complete intra-group
    CZ entanglement. Finally, a concluding global entanglement layer integrates all qubits to enhance
    kernel expressivity under NISQ constraints.
    
    The overall circuit structure (for n qubits) is:
      |Φ(x)⟩ = U_global^(final) · U_subgroup · [⊗_{l=1}^{4} (E_l^(2) · U_hybrid^(l) · E_l^(1))] |0⟩^(⊗n)
    where for each subset l = 0,...,3:
      E_l^(1) = ∏_{i=0}^{n-1} R_{axis}(π · x_{20*l + i})
      E_l^(2) = ∏_{i=0}^{n-1} R_{axis}(π · x_{20*l + n + i})
      U_hybrid^(l) = U_local (ring CZ) · U_global (all-to-all CZ)
      U_subgroup applies CZ within two subgroups (here, qubits [0, ..., n/2-1] and [n/2, ..., n-1])
      U_global^(final) applies a complete all-to-all CZ entanglement
    
    Note: This design expects the input dimension to be 8 * n_qubits. For a 10-qubit simulator, the input
          dimension should be 80.
    """
    def __init__(self, n_qubits: int, rotation_scale: float = 1.0) -> None:
        """Initialize the Hierarchical Pauli Encoding feature map.
        
        Args:
            n_qubits (int): Number of qubits in the quantum circuit. 
            rotation_scale (float, optional): Scaling factor for the rotation angles (multiplied with π and feature value).
                                              Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Define the hierarchical structure parameters
        self.n_subsets: int = 4  # Divide the input into 4 subsets
        self.mini_block_size: int = self.n_qubits  # Each mini-block uses one rotation per qubit
        self.subset_feature_size: int = 2 * self.mini_block_size  # Each subset has 2 mini-blocks
        self.input_dim: int = self.n_subsets * self.subset_feature_size  # Total input dimension
        
        self.rotation_scale: float = rotation_scale
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Pauli Encoding with Targeted Subgroup Entanglement feature map.
        
        Args:
            x (np.ndarray): Input feature vector. Its length must be equal to 8 * n_qubits (e.g., 80 for 10 qubits).
        """
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.input_dim} features, got {x.shape[0]}.")
        
        # Define a helper function for cyclic Pauli rotations
        def apply_cyclic_rotation(angle: float, qubit: int) -> None:
            """Apply a rotation gate chosen cyclically (Rx, Ry, Rz) based on the qubit index.
            
            Args:
                angle (float): Rotation angle (in radians).
                qubit (int): Qubit index on which to apply the rotation.
            """
            # Cycle through [Rx, Ry, Rz] based on qubit index
            gate_choice = qubit % 3
            if gate_choice == 0:
                qml.RX(phi=angle, wires=[qubit])
            elif gate_choice == 1:
                qml.RY(phi=angle, wires=[qubit])
            else:  # gate_choice == 2
                qml.RZ(phi=angle, wires=[qubit])
        
        # Process each subset layer
        for subset in range(self.n_subsets):
            # Calculate base index for current subset in the input vector
            base_idx = subset * self.subset_feature_size
            
            # -----------------------------
            # First Mini-Block Encoding E^(1) for subset
            # -----------------------------
            # For each qubit, use one feature from the first half of the subset
            for qubit in range(self.n_qubits):
                feat_idx = base_idx + qubit
                angle = self.rotation_scale * np.pi * x[feat_idx]
                apply_cyclic_rotation(angle, qubit)
            
            # -----------------------------
            # Hybrid Entanglement Layer U_hybrid^(subset):
            # Combines local (ring) and global (all-to-all) CZ entanglement
            # -----------------------------
            # Local entanglement: nearest-neighbor CZ gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Global entanglement: apply CZ gates among all distinct pairs of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
            
            # -----------------------------
            # Second Mini-Block Encoding E^(2) for subset
            # -----------------------------
            # For each qubit, use one feature from the second half of the subset (offset by mini_block_size)
            for qubit in range(self.n_qubits):
                feat_idx = base_idx + self.n_qubits + qubit
                angle = self.rotation_scale * np.pi * x[feat_idx]
                apply_cyclic_rotation(angle, qubit)
            
        # -----------------------------
        # Targeted Subgroup Entanglement U_subgroup:
        # Partition qubits into subgroups and apply complete CZ entanglement within each subgroup.
        # For simplicity, we partition into 2 groups of equal size.
        # -----------------------------
        subgroup_size = self.n_qubits // 2
        num_subgroups = 2
        for group in range(num_subgroups):
            start = group * subgroup_size
            end = start + subgroup_size
            for i in range(start, end):
                for j in range(i + 1, end):
                    qml.CZ(wires=[i, j])
        
        # -----------------------------
        # Final Global Entanglement U_global^(final):
        # Apply all-to-all CZ entanglement to fully integrate qubit correlations.
        # -----------------------------
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
