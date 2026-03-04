import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedCascadedOverlappingReuploadingFeatureMap(BaseFeatureMap):
    """
    Enhanced Cascaded Overlapping Reuploading Feature Map

    This feature map partitions the 80-dimensional PCA-reduced input data into 10 groups of 8 features, with
    each group assigned to a distinct qubit. The circuit applies the following steps:

      1. U_primary: For each qubit, apply a series of RX(2π·x) and RZ(2π·x) rotations using its assigned 8 features.
      2. U_ring: Apply a ring entanglement layer connecting each qubit to its immediate neighbor in a cyclic manner via CZ gates.
      3. U_pre-ent: Apply a refined pre-entanglement fusion layer connecting each qubit with its next-nearest neighbor using CZ gates.
      4. U_tri (optional): For each contiguous triplet of qubits, apply a tri-qubit interaction layer (a CCZ gate decomposed into two-qubit operations).
      5. U_overlap: Reupload overlapping features by applying RY(π·x) rotations on each qubit using the last 2 features of its group
         and the first 2 features of the next group (with cyclic wrapping).
      6. U_final: Apply a final entanglement layer using CNOT gates connecting each qubit with its immediate neighbor cyclically.

    The overall circuit is defined as:
      |Φ(x)⟩ = U_final ( ⨂₍ᵢ₌₁₎¹⁰ U_overlap^(i)(x) ) U_tri U_pre-ent U_ring ( ⨂₍ᵢ₌₁₎¹⁰ U_primary^(i)(x) ) |0⟩^(⊗10)

    Note:
      - The input x is assumed to have a dimension equal to n_qubits * group_size (default 10 * 8 = 80).
      - The CCZ (tri-qubit) interaction layer is optional due to hardware constraints and can be enabled via the use_tri flag.
    """
    def __init__(self, n_qubits: int, group_size: int = 8, use_tri: bool = False,
                 rx_factor: float = 2 * np.pi, rz_factor: float = 2 * np.pi, ry_overlap: float = np.pi) -> None:
        """
        Initialize the Enhanced Cascaded Overlapping Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically n_qubits=10.
            group_size (int, optional): Number of features per group. Defaults to 8.
            use_tri (bool, optional): Whether to include the tri-qubit interaction layer (CCZ decomposition). Defaults to False.
            rx_factor (float, optional): Scaling factor for RX rotations in primary encoding. Defaults to 2π.
            rz_factor (float, optional): Scaling factor for RZ rotations in primary encoding. Defaults to 2π.
            ry_overlap (float, optional): Scaling factor for RY rotations in the overlapping encoding stage. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.group_size: int = group_size
        self.use_tri: bool = use_tri
        self.rx_factor: float = rx_factor
        self.rz_factor: float = rz_factor
        self.ry_overlap: float = ry_overlap

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Enhanced Cascaded Overlapping Reuploading Feature Map.

        The circuit follows these steps:
          1. Primary encoding: Each qubit is rotated via RX and RZ gates according to its group of 8 features.
          2. Ring entanglement: CZ gates connect each qubit to its immediate neighbor in a cyclic fashion.
          3. Pre-entanglement fusion: CZ gates connect each qubit to its next-nearest neighbor.
          4. Optional tri-qubit interaction: A CCZ gate (decomposed into two-qubit operations) is applied on each triplet
             of contiguous qubits.
          5. Overlapping encoding: Each qubit receives additional RY rotations based on the overlapping features
             (last 2 of its own group and first 2 of the next group).
          6. Final entanglement: CNOT gates connect each qubit with its immediate neighbor cyclically.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * group_size,). For a default 10-qubit system, the input
                            should have 80 features.
        """
        expected_dim = self.n_qubits * self.group_size
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature vector length ({x.shape[0]}) must equal n_qubits * group_size ({expected_dim}).")

        # 1. Primary Encoding: For each qubit, apply RX and RZ rotations using its assigned group of features.
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                feature_val = x[idx]
                qml.RX(phi=self.rx_factor * feature_val, wires=[qubit])
                qml.RZ(phi=self.rz_factor * feature_val, wires=[qubit])

        # 2. Primary Ring Entanglement: Connect each qubit with its immediate neighbor in a cyclic manner using CZ gates.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # 3. Pre-entanglement Fusion: Connect each qubit with its next-nearest neighbor using CZ gates.
        for qubit in range(self.n_qubits):
            next_next = (qubit + 2) % self.n_qubits
            qml.CZ(wires=[qubit, next_next])

        # 4. Optional Tri-Qubit Interaction Layer: Apply a CCZ gate on each contiguous triplet via a decomposition.
        if self.use_tri:
            for qubit in range(self.n_qubits):
                control1 = qubit
                control2 = (qubit + 1) % self.n_qubits
                target = (qubit + 2) % self.n_qubits
                # Decompose CCZ as: H on target, Toffoli on (control1, control2, target), H on target
                qml.Hadamard(wires=[target])
                qml.Toffoli(wires=[control1, control2, target])
                qml.Hadamard(wires=[target])

        # 5. Overlapping Encoding Stage: For each qubit, use overlapping features to apply additional RY rotations.
        for qubit in range(self.n_qubits):
            # Last two features of the current group
            idx1 = qubit * self.group_size + self.group_size - 2
            idx2 = qubit * self.group_size + self.group_size - 1
            qml.RY(phi=self.ry_overlap * x[idx1], wires=[qubit])
            qml.RY(phi=self.ry_overlap * x[idx2], wires=[qubit])
            # First two features of the next group (with cyclic wrapping)
            next_group = (qubit + 1) % self.n_qubits
            idx3 = next_group * self.group_size
            idx4 = next_group * self.group_size + 1
            qml.RY(phi=self.ry_overlap * x[idx3], wires=[qubit])
            qml.RY(phi=self.ry_overlap * x[idx4], wires=[qubit])

        # 6. Final CNOT-based Entanglement Layer: Connect each qubit with its immediate neighbor using CNOT gates.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
