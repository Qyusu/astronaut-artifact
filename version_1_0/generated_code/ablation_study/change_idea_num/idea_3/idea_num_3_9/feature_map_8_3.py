import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SpectrallyTunedMapWithHybridCPandCZEntanglement(BaseFeatureMap):
    """Spectrally Tuned Map with Hybrid CP and CZ Entanglement.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit quantum circuit by uniformly
    interleaving the input features. Each qubit (q = 0, …, 9) receives 8 features corresponding to indices
    {q, q+10, q+20, …, q+70}. The encoding is applied in a symmetric dual-axis manner: the first 4 features on each qubit
    are encoded using R_y rotations and the remaining 4 using R_x rotations. Each rotation angle is computed as
        angle = π * x + (π/5),
    where the offset π/5 is optimized via offline spectral analysis to best match the input’s periodicity.
    
    The entanglement stage (V) consists of several layers to capture correlations at different ranges:
      • A local entanglement layer using CNOT gates connecting adjacent qubits (offset = 1),
      • A medium-range entanglement layer using CNOT gates connecting qubits two apart (offset = 2),
      • A CP entanglement layer using ControlledPhaseShift with a phase of π/2 at an offset of 5,
      • A CZ entanglement layer connecting qubits with offset = 4 to capture complementary phase interactions.
    
    Finally, the encoding is re-uploaded (E') with a cyclic permutation: each qubit’s feature indices are shifted by 1 modulo 8,
    so that the second encoding pass uses indices defined by
          new index = q + n_qubits * ((j + 1) mod 8),
    reinforcing the Fourier spectrum of the quantum state and enhancing the QSVM kernel's discriminative power.
    
    All rotations and entanglement operations are non-trainable and linear. An optional custom ordering for feature indices
    can be provided via the 'weight_order' parameter; otherwise, the default mapping, w(q, j) = q + n_qubits * j, is used.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations; the rotation angle is computed as π * x (default: π).
        rotation_offset (float): Fixed offset for rotations (default: π/5).
        cp_phase (float): Phase for the ControlledPhaseShift gate in the CP entanglement layer (default: π/2).
        cyclic_shift (int): Cyclic shift (mod 8) applied in the re-uploading stage (default: 1).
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
            rotation_scaling (float, optional): Scaling factor for the rotation angles (multiplies the input feature). Defaults to π.
            rotation_offset (float, optional): Fixed offset added to each rotation angle. Defaults to π/5.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gate in the CP layer. Defaults to π/2.
            cyclic_shift (int, optional): Cyclic shift (mod 8) used in the re-uploading stage. Defaults to 1.
            weight_order (list, optional): Custom ordering for feature indices. If None, defaults to w(q, j) = q + n_qubits * j.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.cp_phase = cp_phase
        self.cyclic_shift = cyclic_shift
        self.weight_order = weight_order

        # Set fixed entanglement offsets
        self.cnot_offset1 = 1  # local entanglement (adjacent qubits)
        self.cnot_offset2 = 2  # medium-range entanglement (next-nearest neighbors)
        self.cp_offset = 5     # CP entanglement layer offset
        self.cz_offset = 4     # CZ entanglement layer offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Spectrally Tuned Map with Hybrid CP and CZ Entanglement.
        
        The input x should be an 80-dimensional numpy array (normalized to [0, 1]).
        
        The circuit is divided into three parts:
          E  : Initial Encoding, which applies dual-axis rotations on each qubit using the default feature mapping.
          V  : Entanglement Stage, which applies a series of CNOT, CP, and CZ layers:
                  - A CNOT layer with offset = 1 (adjacent qubits),
                  - A CNOT layer with offset = 2 (next-nearest neighbors),
                  - A CP layer with ControlledPhaseShift (phase = cp_phase) at offset = 5,
                  - A CZ layer at offset = 4.
          E' : Re-uploading Encoding, where each qubit uses a cyclic permutation of its 8 feature indices by shifting by 1 modulo 8.
        
        For each qubit q and for each rotation in E, the feature index is given by:
            index = q + n_qubits * j, where j is the feature position (0 ≤ j ≤ 7).
        In E, for j = 0,...,3, an R_y rotation is applied; for j = 4,...,7, an R_x rotation is applied.
        The rotation angle is computed as:
            angle = rotation_scaling * x[index] + rotation_offset.
        In E', the feature index is permuted as:
            new_index = q + n_qubits * ((j + cyclic_shift) mod 8).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # Part E: Initial Encoding
        for q in range(self.n_qubits):
            # For j = 0 to 3: apply R_y rotations
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # For j = 4 to 7: apply R_x rotations
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
        
        # Part V: Entanglement Stage
        # CNOT layer with offset = 1 (adjacent qubits)
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CNOT layer with offset = 2 (next-nearest neighbors)
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CP entanglement layer with offset = 5
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        # CZ entanglement layer with offset = 4
        for q in range(self.n_qubits):
            target = (q + self.cz_offset) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Part E': Re-uploading Encoding with Cyclic Permutation (shift by cyclic_shift modulo 8)
        for q in range(self.n_qubits):
            # For j = 0 to 3: apply R_y rotations with permuted feature index
            for j in range(4):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # For j = 4 to 7: apply R_x rotations with permuted feature index
            for j in range(4, 8):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
