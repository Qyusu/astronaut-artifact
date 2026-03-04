import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPermutedMapWithRetunedExtraCZPhase(BaseFeatureMap):
    """Cyclic Permuted Map with Retuned Extra CZ Phase.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit circuit by uniformly
    interleaving the input features. Each qubit (q = 0,...,9) receives 8 features from indices {q, q+10, q+20, ..., q+70}.
    The encoding is performed via a symmetric dual-axis scheme: the first 4 features are encoded using R_y rotations
    and the remaining 4 using R_x rotations. In both cases, the rotation angle is computed as:

        angle = π * x + (π/6),

    which preserves the periodic structure of the normalized data.
    
    The entanglement stage (V) is constructed from multiple layers:
      • A local CNOT layer connecting adjacent qubits (offset = 1),
      • A medium-range CNOT layer connecting qubits with offset = 2,
      • A CP entanglement layer connecting qubits with offset = 5 using ControlledPhaseShift with phase π/2,
      • An extra CZ layer connecting qubits with offset = 4 using a diagonal unitary that applies a phase of π/6.
    
    Finally, during the re-uploading stage (E'), a cyclic permutation with a one-position shift is applied to the
    feature indices, so that for each qubit the new feature index becomes:

        new_index = q + n_qubits * ((j + 1) mod 8)

    This reordering diversifies inter-feature interactions and reinforces the Fourier characteristics of the state.
    
    All operations are non-trainable and linear. An optional custom ordering for feature indices can be provided
    via the 'weight_order' parameter; by default, the mapping is w(q, j) = q + n_qubits * j.
    
    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        rotation_offset (float): Fixed offset for rotations (default: π/6).
        cp_phase (float): Phase for the ControlledPhaseShift gate in the CP entanglement layer (default: π/2).
        cz_phase (float): Phase applied in the extra CZ layer (default: π/6).
        cyclic_shift (int): Cyclic shift (mod 8) for re-uploading stage (default: 1).
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/6,
                 cp_phase: float = np.pi/2,
                 cz_phase: float = np.pi/6,
                 cyclic_shift: int = 1,
                 weight_order: list = None) -> None:
        """Initialize the Cyclic Permuted Map with Retuned Extra CZ Phase feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for the rotation angles. Defaults to π.
            rotation_offset (float, optional): Fixed offset to be added to each rotation. Defaults to π/6.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gate in the CP layer. Defaults to π/2.
            cz_phase (float, optional): Phase for the extra CZ layer. Defaults to π/6.
            cyclic_shift (int, optional): Cyclic shift applied in the re-uploading stage (mod 8). Defaults to 1.
            weight_order (list, optional): Custom ordering for feature indices; if None, defaults to uniform interleaving.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.cp_phase = cp_phase
        self.cz_phase = cz_phase
        self.cyclic_shift = cyclic_shift
        self.weight_order = weight_order

        # Fixed entanglement offsets
        self.cnot_offset1 = 1  # adjacent qubits
        self.cnot_offset2 = 2  # next-nearest neighbors
        self.cp_offset = 5     # CP layer offset
        self.cz_offset = 4     # CZ layer offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Permuted Map with Retuned Extra CZ Phase.
        
        The input x must be an 80-dimensional numpy array (normalized to [0, 1]). It is uniformly interleaved so that
        each of the 10 qubits holds 8 features. The circuit is constructed in three stages:
          E  : Initial Encoding
          V  : Entanglement Stage
          E' : Re-uploading Encoding with Cyclic Permutation
        
        In the initial encoding E, for each qubit q:
          - For positions j = 0,1,2,3, an R_y rotation is applied with angle = rotation_scaling * x[index] + rotation_offset,
            where index = q + n_qubits * j (or custom weight_order is used).
          - For positions j = 4,5,6,7, an R_x rotation is applied with the same angle formula.
        
        In the entanglement stage V, the following layers are applied sequentially:
          1. A CNOT layer with offset = cnot_offset1 (connecting qubit q to (q+1) mod n_qubits).
          2. A CNOT layer with offset = cnot_offset2 (connecting qubit q to (q+2) mod n_qubits).
          3. A CP layer with ControlledPhaseShift (phase = cp_phase) connecting qubit q to (q+cp_offset) mod n_qubits.
          4. A CZ layer with a retuned phase using a diagonal unitary with exponent exp(i * cz_phase), applied on qubits q and
             (q+cz_offset) mod n_qubits.
        
        In the re-uploading stage E', for each qubit q the feature indices are permuted by shifting by cyclic_shift modulo 8,
        so that for each original feature position j the new index is computed as:

                new_index = q + n_qubits * ((j + cyclic_shift) mod 8)
        and the same dual-axis rotations are applied as in E.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # Stage E: Initial Encoding
        for q in range(self.n_qubits):
            # Apply R_y rotations for the first 4 features
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # Apply R_x rotations for the remaining 4 features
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
        # Extra CZ layer with offset = cz_offset, using a diagonal unitary with diagonal [1, 1, 1, exp(i * cz_phase)]
        for q in range(self.n_qubits):
            target = (q + self.cz_offset) % self.n_qubits
            diag = np.array([1, 1, 1, np.exp(1j * self.cz_phase)])
            qml.DiagonalQubitUnitary(diag, wires=[q, target])
        
        # Stage E': Re-uploading Encoding with Cyclic Permutation
        for q in range(self.n_qubits):
            # For j = 0 to 3, apply R_y rotations using permuted feature indices
            for j in range(4):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # For j = 4 to 7, apply R_x rotations using permuted feature indices
            for j in range(4, 8):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
