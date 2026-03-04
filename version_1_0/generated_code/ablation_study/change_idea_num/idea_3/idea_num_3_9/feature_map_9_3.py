import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SpectrallyTunedMapWithHybridCPandCZEntanglement(BaseFeatureMap):
    """Spectrally Tuned Map with Hybrid CP and CZ Entanglement.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit quantum circuit by uniformly
    interleaving the input features. Each qubit (q = 0, ..., 9) receives 8 features from indices {q, q+10, q+20, ..., q+70}.
    The encoding is applied in a symmetric dual-axis manner: the first 4 features on each qubit are encoded via R_y rotations
    and the remaining 4 via R_x rotations. Both types of rotations use an angle computed as
        angle = π * x + (π/5),
    where the offset π/5 is determined via offline spectral tuning to match the data’s periodicity.
    
    The entanglement stage (V) consists of multiple layers:
      • A local entanglement layer using CNOT gates with an offset of 1 (adjacent qubits),
      • A medium-range entanglement layer using CNOT gates with an offset of 2 (next-nearest neighbors),
      • A CP entanglement layer using ControlledPhaseShift with phase π/2 at an offset of 5 for long-range correlations,
      • A CZ entanglement layer using CZ gates at an offset of 4 to capture complementary phase interactions.
    
    Finally, the encoding is re-uploaded (E') using a cyclic permutation with a shift of 1. For each qubit,
    the feature index in the re-uploading stage is given by:
         new_index = q + n_qubits * ((j + 1) mod 8),
    where j is the original feature position (0 ≤ j ≤ 7). This reinforces the Fourier spectrum of the quantum state
    and enhances the QSVM kernel's discriminative power.
    
    All operations are non-trainable and linear. An optional custom ordering for feature indices can be supplied via the
    'weight_order' parameter; otherwise, the default mapping w(q, j) = q + n_qubits * j is used.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        rotation_offset (float): Fixed offset added to each rotation (default: π/5).
        cp_phase (float): Phase for the ControlledPhaseShift gate (default: π/2).
        cyclic_shift (int): Cyclic shift (mod 8) used in the re-uploading stage (default: 1).
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/5,
                 cp_phase: float = np.pi/2,
                 cyclic_shift: int = 1,
                 weight_order: list = None) -> None:
        """Initialize the Spectrally Tuned Map with Hybrid CP and CZ Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotation angles. Defaults to π.
            rotation_offset (float, optional): Fixed offset for rotations. Defaults to π/5.
            cp_phase (float, optional): Phase for the CP entanglement layer. Defaults to π/2.
            cyclic_shift (int, optional): Cyclic shift for re-uploading stage (mod 8). Defaults to 1.
            weight_order (list, optional): Custom ordering for feature indices. If None, defaults to uniform interleaving.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.cp_phase = cp_phase
        self.cyclic_shift = cyclic_shift
        self.weight_order = weight_order
        
        # Fixed entanglement offsets
        self.cnot_offset1 = 1  # Local CNOT layer (adjacent qubits)
        self.cnot_offset2 = 2  # Next-nearest neighbor CNOT layer
        self.cp_offset = 5     # CP layer offset
        self.cz_offset = 4     # CZ layer offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Spectrally Tuned Map with Hybrid CP and CZ Entanglement.
        
        The feature vector x is expected to be an 80-dimensional numpy array (normalized to [0, 1]).
        
        The circuit comprises three stages:
          E  : Initial Encoding
          V  : Entanglement Stage
          E' : Re-uploading Encoding (with cyclic permutation)
        
        E: For each qubit q (0 ≤ q < n_qubits):
             - For j = 0, 1, 2, 3: apply R_y rotation with angle = rotation_scaling * x[q + n_qubits * j] + rotation_offset.
             - For j = 4, 5, 6, 7: apply R_x rotation with the same angle formula.
        
        V: For each qubit q:
             - Apply a CNOT gate with target (q + cnot_offset1) mod n_qubits.
             - Apply a CNOT gate with target (q + cnot_offset2) mod n_qubits.
             - Apply a ControlledPhaseShift gate with phase cp_phase and target (q + cp_offset) mod n_qubits.
             - Apply a CZ gate with target (q + cz_offset) mod n_qubits.
        
        E': For each qubit q, the feature indices are cyclically permuted by shifting by cyclic_shift modulo 8. That is, for each j:
             new_index = q + n_qubits * ((j + cyclic_shift) mod 8).
             Then for j = 0,1,2,3, apply R_y; for j = 4,5,6,7, apply R_x with the same angle formula as in E.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # Stage E: Initial Encoding
        for q in range(self.n_qubits):
            # R_y rotations for j = 0 to 3
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for j = 4 to 7
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
        
        # Stage V: Entanglement
        # CNOT layer with offset = 1
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CNOT layer with offset = 2
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CP layer with offset = cp_offset
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        # CZ layer with offset = cz_offset
        for q in range(self.n_qubits):
            target = (q + self.cz_offset) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Stage E': Re-uploading Encoding with Cyclic Permutation
        for q in range(self.n_qubits):
            # For j = 0 to 3: apply R_y rotations using permuted feature indices
            for j in range(4):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # For j = 4 to 7: apply R_x rotations using permuted feature indices
            for j in range(4, 8):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
