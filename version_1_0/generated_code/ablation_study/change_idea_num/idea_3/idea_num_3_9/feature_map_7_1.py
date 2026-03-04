import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SymmetricDualAxisMapWithVariableCPPhase(BaseFeatureMap):
    """Symmetric Dual-Axis Map with Variable CP Phase.

    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit quantum circuit by
    uniformly interleaving the input features across qubits. Each qubit receives 8 features (from indices
    {q, q+10, q+20, ..., q+70} for qubit q, 0 ≤ q < 10) which are symmetrically split: the first 4 features
    are encoded via R_y rotations and the remaining 4 via R_x rotations. Both rotation sets use a fixed offset
    of π/6, so that the rotation angle is computed as
        angle = π * x + π/6,
    preserving the periodic structure of the normalized data.

    The entanglement stage applies a multi-layer scheme:
      1. A circular layer of adjacent CNOT gates (offset = 1) to capture local correlations.
      2. A circular layer of next-nearest neighbor CNOT gates (offset = 2) to capture medium-range correlations.
      3. A CP entanglement layer using ControlledPhaseShift with a phase of π/2 and an offset of 5 to induce global
         correlations.

    Finally, a re-uploading encoding stage is applied after entanglement using a cyclic permutation of feature
    indices. In this re-uploading stage, for each qubit the feature index is shifted by one modulo the feature count (8),
    thereby diversifying the inter-feature interplay and enhancing the Fourier spectrum representation of the state.

    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        rotation_offset (float): Fixed offset for both R_y and R_x rotations (default: π/6).
        ent_offset1 (int): Offset for the adjacent CNOT entanglement layer (default: 1).
        ent_offset2 (int): Offset for the next-nearest neighbor CNOT entanglement layer (default: 2).
        cp_offset (int): Offset for the CP entanglement layer (default: 5).
        cp_phase (float): Phase for the ControlledPhaseShift gate (default: π/2).
        weight_order (list or None): Optional custom ordering for feature indices. If None, the default mapping
                                     w(q, j) = q + n_qubits * j is used.
        cyclic_shift (int): Cyclic shift applied in the re-uploading stage (default: 1).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/6,
                 ent_offset1: int = 1,
                 ent_offset2: int = 2,
                 cp_offset: int = 5,
                 cp_phase: float = np.pi/2,
                 weight_order: list = None,
                 cyclic_shift: int = 1) -> None:
        """Initialize the Symmetric Dual-Axis Map with Variable CP Phase.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotations. Defaults to π.
            rotation_offset (float, optional): Fixed offset for rotations. Defaults to π/6.
            ent_offset1 (int, optional): Offset for adjacent CNOT entanglement. Defaults to 1.
            ent_offset2 (int, optional): Offset for next-nearest neighbor CNOT entanglement. Defaults to 2.
            cp_offset (int, optional): Offset for the CP entanglement layer. Defaults to 5.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gate. Defaults to π/2.
            weight_order (list, optional): Custom ordering for feature indices. If None, defaults to uniform interleaving.
            cyclic_shift (int, optional): Cyclic shift for re-uploading stage. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.cp_offset = cp_offset
        self.cp_phase = cp_phase
        self.weight_order = weight_order
        self.cyclic_shift = cyclic_shift

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Symmetric Dual-Axis Map with Variable CP Phase.

        The input x is an 80-dimensional numpy array (normalized to [0, 1]). For each qubit q (0 ≤ q < n_qubits), the
        features are uniformly interleaved from indices {q, q+10, q+20, ..., q+70}.

        First Encoding Layer (E):
          - For j = 0 to 3: apply R_y rotations with angle = π*x + π/6.
          - For j = 4 to 7: apply R_x rotations with angle = π*x + π/6.

        Entanglement Stage (V):
          - Apply a circular layer of CNOT gates with offset = 1.
          - Apply a circular layer of CNOT gates with offset = 2.
          - Apply a circular layer of CNOT gates with offset = 3 to capture extended correlations.
          - Apply a CP layer with ControlledPhaseShift (phase π/2) with offset = 5.

        Second Encoding Layer (E') [Data Re-uploading]:
          For each qubit, the feature indices are cyclically permuted by shifting by one (mod 8); that is,
          for each j, use index = q + n_qubits * ((j + cyclic_shift) mod 8), and then apply the same rotations as in E.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer (E)
        for q in range(self.n_qubits):
            # R_y rotations for first 4 features
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for remaining 4 features
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
        
        # Entanglement Stage (V)
        # Tier 1: CNOT with offset = 1 (adjacent qubits)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 2: CNOT with offset = 2 (next-nearest neighbors)
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 3: CNOT with offset = 3 (extended correlations)
        for q in range(self.n_qubits):
            target = (q + 3) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 4: CP entanglement using ControlledPhaseShift with phase π/2 and offset = 5
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # Second Encoding Layer (E') - Data Re-uploading with Cyclic Permutation
        for q in range(self.n_qubits):
            # For each rotation, shift the feature index by cyclic_shift modulo 8
            for j in range(4):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            for j in range(4, 8):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
