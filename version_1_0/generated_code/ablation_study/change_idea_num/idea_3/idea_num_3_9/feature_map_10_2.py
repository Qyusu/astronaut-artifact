import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedEntanglementMapWithMinimalReuploading(BaseFeatureMap):
    """Simplified Entanglement Map with Minimal Re-Uploading.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit circuit by uniformly
    interleaving the input features so that each qubit receives 8 features. The encoding is applied in a dual-axis
    manner: the first 4 features on each qubit are encoded via R_y rotations and the remaining 4 via R_x rotations.
    Each rotation angle is computed as:

        angle = π * x + (π/6),

    which preserves the periodic structure of the normalized data. 
    
    The entanglement stage (V) is simplified and consists of:
      • A local CNOT layer with offset 1 (adjacent qubits),
      • A medium-range CNOT layer with offset 2 (next-nearest neighbors),
      • A CP layer using ControlledPhaseShift with phase π/2 at offset 5 to capture long-range correlations.
    
    Finally, in the re-uploading stage (E'), a cyclic permutation with a one-position shift (modulo 8) is applied to
    the feature indices, thereby reassigning the mapping and reinforcing diverse inter-feature interactions.
    
    The overall circuit is defined as:
        |Φ(x)⟩ = E · V · E' |0⟩,
    with
        E  = ∏(q=0 to 9) [ ∏(j=0 to 3) R_y^(q)(π·x_{q+10j} + π/6) · ∏(j=4 to 7) R_x^(q)(π·x_{q+10j} + π/6) ],
        V  = (∏(q=0 to 9) CNOT_{q,(q+1) mod 10}) · (∏(q=0 to 9) CNOT_{q,(q+2) mod 10}) · (∏(q=0 to 9) CP_{q,(q+5) mod 10}^(π/2)),
        E' = ∏(q=0 to 9) [ ∏(j=0 to 3) R_y^(q)(π·x_{q+10((j+1) mod 8)} + π/6) · ∏(j=4 to 7) R_x^(q)(π·x_{q+10((j+1) mod 8)} + π/6) ].
    
    All parameters are fixed and non-trainable to ensure robust, linear encoding that is well-suited for QSVM kernels on NISQ devices.
    
    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        rotation_scaling (float): Scaling factor applied to the input feature in the rotation angle (default is π).
        rotation_offset (float): Fixed offset added to each rotation angle (default is π/6).
        cp_phase (float): Phase for the ControlledPhaseShift gate in the CP layer (default is π/2).
        cyclic_shift (int): Cyclic shift (mod 8) applied in the re-uploading stage (default is 1).
        weight_order (list or None): Optional custom ordering for feature indices. If None, defaults to
                                     w(q, j) = q + n_qubits * j.
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/6,
                 cp_phase: float = np.pi/2,
                 cyclic_shift: int = 1,
                 weight_order: list = None) -> None:
        """Initialize the Simplified Entanglement Map with Minimal Re-Uploading feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotations. Defaults to π.
            rotation_offset (float, optional): Fixed offset added to the rotation angles. Defaults to π/6.
            cp_phase (float, optional): Phase for the CP entanglement layer. Defaults to π/2.
            cyclic_shift (int, optional): Cyclic shift for the re-uploading stage (mod 8). Defaults to 1.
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
        self.cnot_offset1 = 1  # adjacent qubits
        self.cnot_offset2 = 2  # next-nearest neighbors
        self.cp_offset = 5     # CP layer offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Entanglement Map with Minimal Re-Uploading.
        
        The input feature vector x must be an 80-dimensional numpy array (normalized to [0, 1]).
        
        Stage E (Initial Encoding):
          For each qubit q (0 ≤ q < n_qubits):
            - For feature positions j = 0 to 3, apply R_y with angle = rotation_scaling * x[index] + rotation_offset,
              where index = q + n_qubits * j.
            - For feature positions j = 4 to 7, apply R_x with the same angle formula.
        
        Stage V (Entanglement):
          - Apply a CNOT layer with offset = cnot_offset1.
          - Apply a CNOT layer with offset = cnot_offset2.
          - Apply a CP layer (ControlledPhaseShift) with phase cp_phase and offset = cp_offset.
        
        Stage E' (Re-Uploading):
          For each qubit q, the feature indices are cyclically permuted by shifting by cyclic_shift (mod 8):
              new_index = q + n_qubits * ((j + cyclic_shift) mod 8).
          The same dual-axis rotations as in E are then applied using these new indices.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # Stage E: Initial Encoding
        for q in range(self.n_qubits):
            # R_y rotations for feature positions 0 to 3
            for j in range(4):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for feature positions 4 to 7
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
        # CP layer with offset = 5
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # Stage E': Re-Uploading Encoding with Cyclic Permutation (shift by cyclic_shift mod 8)
        for q in range(self.n_qubits):
            # For feature positions 0 to 3: apply R_y rotations
            for j in range(4):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RY(phi=angle, wires=[q])
            # For feature positions 4 to 7: apply R_x rotations
            for j in range(4, 8):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                qml.RX(phi=angle, wires=[q])
