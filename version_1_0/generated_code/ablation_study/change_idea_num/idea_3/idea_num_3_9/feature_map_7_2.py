import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SpectrallyTunedSymmetricDualAxisMapWithExtraCPEntanglement(BaseFeatureMap):
    """Spectrally Tuned Symmetric Dual-Axis Map with Extra CP Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit quantum circuit by uniformly
    interleaving the input features. Each qubit receives 8 features (from indices {q, q+10, q+20, ..., q+70} for qubit q, 0 ≤ q < 10),
    which are symmetrically split: the first 4 features are encoded via R_y rotations and the remaining 4 via R_x rotations.
    Both sets of rotations are applied with an angle computed as

        angle = π * x + (π/4),

    where the fixed offset π/4 has been spectrally tuned to best match the periodicity of the normalized data.
    
    The entanglement layer (V) comprises multiple sub-layers:
      1. A circular layer of CNOT gates with an offset of 1, connecting adjacent qubits.
      2. A circular layer of CNOT gates with an offset of 2, connecting next-nearest neighbors.
      3. A CP entanglement layer using ControlledPhaseShift with a phase of π/2 and an offset of 5.
      4. An additional CP entanglement layer using ControlledPhaseShift with a phase of π/2 and an offset of 4.
    
    Between the entanglement operator and the re-uploading stage, a non-trainable linear regularization layer (implemented as an
    Identity operation) is inserted to help control the overall Lipschitz constant and enhance noise resilience.
    
    Finally, the encoding is re-uploaded (E') without any permutation, reinforcing the Fourier spectrum representation
    of the quantum state and thereby enhancing the QSVM kernel's discriminative power.
    
    The overall circuit is given by:
        |Φ(x)⟩ = E · V · R · E |0⟩,
    where E is the initial symmetric dual-axis encoding, V is the combined entanglement operator, and R is the
    regularization layer.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        rotation_offset (float): Fixed offset for rotations (default: π/4).
        ent_offset1 (int): Offset for the adjacent CNOT layer (default: 1).
        ent_offset2 (int): Offset for the next-nearest neighbor CNOT layer (default: 2).
        cp_offset1 (int): Offset for the first CP entanglement layer (default: 5).
        cp_offset2 (int): Offset for the second CP entanglement layer (default: 4).
        cp_phase (float): Phase for the CP entanglement layers (default: π/2).
        weight_order (list or None): Optional custom ordering for feature indices. If None, the default mapping
                                     w(q, j) = q + n_qubits * j is used.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/4,
                 ent_offset1: int = 1,
                 ent_offset2: int = 2,
                 cp_offset1: int = 5,
                 cp_offset2: int = 4,
                 cp_phase: float = np.pi/2,
                 weight_order: list = None) -> None:
        """Initialize the Spectrally Tuned Symmetric Dual-Axis Map with Extra CP Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotations (multiplies the input feature). Defaults to π.
            rotation_offset (float, optional): Fixed offset for both R_y and R_x rotations. Defaults to π/4.
            ent_offset1 (int, optional): Offset for the adjacent CNOT entanglement layer. Defaults to 1.
            ent_offset2 (int, optional): Offset for the next-nearest neighbor CNOT entanglement layer. Defaults to 2.
            cp_offset1 (int, optional): Offset for the first CP entanglement layer. Defaults to 5.
            cp_offset2 (int, optional): Offset for the second CP entanglement layer. Defaults to 4.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gates. Defaults to π/2.
            weight_order (list, optional): Custom ordering for feature indices. Defaults to None (uniform interleaving).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.cp_offset1 = cp_offset1
        self.cp_offset2 = cp_offset2
        self.cp_phase = cp_phase
        self.weight_order = weight_order

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Spectrally Tuned Symmetric Dual-Axis Map with Extra CP Entanglement.
        
        The input x is expected to be an 80-dimensional numpy array, normalized to [0, 1].
        The encoding is applied in three stages:
          E  : The initial symmetric dual-axis encoding where for each qubit q (0 ≤ q < n_qubits):
                 - For j = 0,1,2,3: Apply R_y with angle = π*x[q + 10*j] + π/4.
                 - For j = 4,5,6,7: Apply R_x with angle = π*x[q + 10*j] + π/4.
          V  : The entanglement stage, consisting of:
                 - A circular layer of CNOT gates with offset = 1.
                 - A circular layer of CNOT gates with offset = 2.
                 - A CP entanglement layer using ControlledPhaseShift with phase π/2 and offset = cp_offset1.
                 - A CP entanglement layer using ControlledPhaseShift with phase π/2 and offset = cp_offset2.
          R  : A non-trainable linear regularization layer (implemented as an Identity gate on each qubit).
          E' : A second (re-uploading) encoding identical to E.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer (E)
        for q in range(self.n_qubits):
            # R_y rotations for the first 4 features
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for the remaining 4 features
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
        
        # Entanglement Stage (V)
        # Tier 1: CNOT layer with offset = 1 (adjacent qubits)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 2: CNOT layer with offset = 2 (next-nearest neighbors)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 3: CP entanglement layer with offset = cp_offset1 and phase = cp_phase
        for q in range(self.n_qubits):
            target = (q + self.cp_offset1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # Tier 4: CP entanglement layer with offset = cp_offset2 and phase = cp_phase
        for q in range(self.n_qubits):
            target = (q + self.cp_offset2) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # Non-trainable Linear Regularization Layer (R)
        for q in range(self.n_qubits):
            qml.Identity(wires=[q])
        
        # Second Encoding Layer (Data Re-uploading, E')
        for q in range(self.n_qubits):
            # R_y rotations for the first 4 features (re-uploading)
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for the remaining 4 features (re-uploading)
            for j in range(4, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
