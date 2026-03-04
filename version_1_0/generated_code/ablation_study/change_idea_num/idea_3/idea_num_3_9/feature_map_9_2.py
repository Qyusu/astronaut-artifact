import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RandomizedReuploadingWithOptimizedOffsets(BaseFeatureMap):
    """Randomized Reuploading with Optimized Offsets.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit circuit by uniformly
    interleaving the input features so that each qubit (q = 0,...,9) receives 8 features (from indices
    q, q+10, q+20, ..., q+70). A dual-axis encoding is then applied on each qubit by splitting the 8 features equally:
      - The first 4 features are encoded using R_y rotations
      - The remaining 4 features are encoded using R_x rotations
    with each rotation applying an angle computed as

        angle = (π * x) + (π/6)
    
    The entanglement stage (V) is composed of three layers:
      1. A local CNOT layer with an offset of 1 (coupling adjacent qubits),
      2. A medium-range CNOT layer with an offset of 2 (coupling next-nearest neighbors),
      3. A CP layer using ControlledPhaseShift with a phase of π/2 at an offset of 5 to capture long-range correlations.
    
    In the reuploading stage (E_P), a fixed randomized permutation P (chosen to be near the identity, e.g. [0,1,2,3,4,5,7,6])
    is applied to the feature indices. That is, for each qubit the feature index used in the second encoding becomes:

          new_index = q + n_qubits * (P(j))

    for each feature position j. This cyclic reassignment increases the diversity of inter-feature interactions and further
    reinforces the Fourier spectral characteristics of the quantum state, while keeping the encoding non-trainable and linear.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        rotation_offset (float): Fixed offset added to the rotation angles (default: π/6).
        cnot_offset1 (int): Offset for the first (local) CNOT layer (default: 1).
        cnot_offset2 (int): Offset for the second (medium-range) CNOT layer (default: 2).
        cp_offset (int): Offset for the CP entanglement layer (default: 5).
        cp_phase (float): Phase for the ControlledPhaseShift gate (default: π/2).
        perm (list): A fixed randomized permutation of {0,1,...,7} used in the re-uploading stage (default: [0,1,2,3,4,5,7,6]).
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/6,
                 cnot_offset1: int = 1,
                 cnot_offset2: int = 2,
                 cp_offset: int = 5,
                 cp_phase: float = np.pi/2,
                 perm: list = None) -> None:
        """Initialize the Randomized Reuploading with Optimized Offsets feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotations. Defaults to π.
            rotation_offset (float, optional): Fixed offset for rotations. Defaults to π/6.
            cnot_offset1 (int, optional): Offset for the first CNOT layer. Defaults to 1.
            cnot_offset2 (int, optional): Offset for the second CNOT layer. Defaults to 2.
            cp_offset (int, optional): Offset for the CP entanglement layer. Defaults to 5.
            cp_phase (float, optional): Phase for the CP gate. Defaults to π/2.
            perm (list, optional): A fixed randomized permutation for reuploading. Defaults to [0, 1, 2, 3, 4, 5, 7, 6].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.cnot_offset1 = cnot_offset1
        self.cnot_offset2 = cnot_offset2
        self.cp_offset = cp_offset
        self.cp_phase = cp_phase
        # Set default near-identity permutation if none provided
        self.perm = perm if perm is not None else [0, 1, 2, 3, 4, 5, 7, 6]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Randomized Reuploading with Optimized Offsets feature map.
        
        The input x must be an 80-dimensional numpy array (normalized to [0, 1]). It is uniformly interleaved so that
        each of the 10 qubits holds 8 features. The encoding proceeds in three stages:
          E  : Initial encoding using dual-axis rotations (R_y for the first 4 features and R_x for the last 4),
          V  : Entanglement stage using CNOT and CP gates, and
          E_P: Reuploading encoding where the feature indices are reassigned via a fixed randomized permutation.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # E: Initial Encoding
        for q in range(self.n_qubits):
            # First 4 features with R_y rotations
            for j in range(4):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # Last 4 features with R_x rotations
            for j in range(4, 8):
                feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
                
        # V: Entanglement Stage
        # CNOT layer with offset = cnot_offset1 (adjacent qubits)
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CNOT layer with offset = cnot_offset2 (next-nearest neighbors)
        for q in range(self.n_qubits):
            target = (q + self.cnot_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # CP layer with offset = cp_offset (long-range correlations)
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])

        # E_P: Reuploading Encoding with Fixed Randomized Permutation
        for q in range(self.n_qubits):
            # For positions 0 to 3: use R_y rotations
            for j in range(4):
                permuted_j = self.perm[j]
                feature_index = q + self.n_qubits * permuted_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # For positions 4 to 7: use R_x rotations
            for j in range(4, 8):
                permuted_j = self.perm[j]
                feature_index = q + self.n_qubits * permuted_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
