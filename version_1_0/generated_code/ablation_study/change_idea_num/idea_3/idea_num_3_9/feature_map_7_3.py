import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridCyclicReuploadingMapWithRyBiasAndExtendedCPAtOffset4(BaseFeatureMap):
    """Hybrid Cyclic Reuploading Map with R_y Bias and Extended CP at Offset 4.
    
    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit circuit by uniformly
    interleaving the features. Each qubit (0 <= q < 10) receives 8 features drawn from indices {q, q+10, q+20, ..., q+70}.
    A biased grouping is applied on each qubit such that 5 features are dedicated to R_y rotations and 3 to R_x rotations.
    The rotation angles are computed as:
      - For R_y: angle = π * x + π/6
      - For R_x: angle = π * x + π/8
    
    The entanglement stage (V) consists of:
      - A circular layer of CNOT gates with offset 1 (adjacent qubits).
      - A circular layer of CNOT gates with offset 2 (next-nearest neighbors).
      - A CP entanglement layer using ControlledPhaseShift with phase π/2 at offset 4.
    
    In the re-uploading stage (E'), a cyclic permutation is applied to the feature indices by shifting them by one modulo 8,
    thereby reassigning the feature-to-qubit mapping and enhancing the Fourier spectrum representation.
    
    The overall circuit is given by:
      |Φ(x)⟩ = E_biased · V · E_perm |0⟩,
    where
      E_biased = ∏(q=0 to 9) [ ∏(j=0 to 4) R_y^(q)(π·x_{q+10j} + π/6) · ∏(j=5 to 7) R_x^(q)(π·x_{q+10j} + π/8) ],
      V = [∏(q=0 to 9) CNOT_{q,(q+1) mod 10}] · [∏(q=0 to 9) CNOT_{q,(q+2) mod 10}] · [∏(q=0 to 9) CP_{q,(q+4) mod 10}^{(π/2)}],
      E_perm = ∏(q=0 to 9) [ ∏(j=0 to 4) R_y^(q)(π·x_{q+10((j+1) mod 8)} + π/6) · ∏(j=5 to 7) R_x^(q)(π·x_{q+10((j+1) mod 8)} + π/8) ].
    
    All parameters are non-trainable and the mapping is linear, with optional support for a custom feature ordering via weight_order.
    """

    def __init__(self, n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 ry_offset: float = np.pi/6,
                 rx_offset: float = np.pi/8,
                 ent_offset1: int = 1,
                 ent_offset2: int = 2,
                 cp_offset: int = 4,
                 cp_phase: float = np.pi/2,
                 weight_order: list = None,
                 cyclic_shift: int = 1) -> None:
        """Initialize the Hybrid Cyclic Reuploading Map with R_y Bias and Extended CP at Offset 4.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotations (multiplies the input feature). Defaults to π.
            ry_offset (float, optional): Fixed offset for R_y rotations. Defaults to π/6.
            rx_offset (float, optional): Fixed offset for R_x rotations. Defaults to π/8.
            ent_offset1 (int, optional): Offset for the adjacent CNOT entanglement layer. Defaults to 1.
            ent_offset2 (int, optional): Offset for the next-nearest neighbor CNOT entanglement layer. Defaults to 2.
            cp_offset (int, optional): Offset for the CP entanglement layer. Defaults to 4.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gate. Defaults to π/2.
            weight_order (list, optional): Custom ordering for feature indices. If None, defaults to uniform interleaving.
            cyclic_shift (int, optional): Cyclic shift (mod 8) for the re-uploading stage. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.ry_offset = ry_offset
        self.rx_offset = rx_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.cp_offset = cp_offset
        self.cp_phase = cp_phase
        self.weight_order = weight_order
        self.cyclic_shift = cyclic_shift

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Cyclic Reuploading Map with R_y Bias and Extended CP at Offset 4.
        
        The input x should be an 80-dimensional numpy array (normalized to [0, 1]).
        Each qubit q (0 <= q < n_qubits) is assigned 8 features uniformly from indices:
            feature index = q + n_qubits * j, for j = 0,...,7.
        
        E_biased (Initial Encoding):
          For each qubit q:
            - For j = 0 to 4: apply R_y with angle = rotation_scaling * x[feature_index] + ry_offset.
            - For j = 5 to 7: apply R_x with angle = rotation_scaling * x[feature_index] + rx_offset.
        
        V (Entanglement Stage):
          - Apply a CNOT layer with offset = ent_offset1.
          - Apply a CNOT layer with offset = ent_offset2.
          - Apply a CP layer with ControlledPhaseShift (phase cp_phase) with offset = cp_offset.
        
        E_perm (Re-uploading with Cyclic Permutation):
          For each qubit q, for each j in [0,7], compute a permuted index:
              new_j = (j + cyclic_shift) mod 8, and then
            - For new_j in [0,1,2,3,4]: apply R_y with angle = rotation_scaling * x[q + n_qubits * new_j] + ry_offset.
            - For new_j in [5,6,7]: apply R_x with angle = rotation_scaling * x[q + n_qubits * new_j] + rx_offset.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # E_biased: Initial Encoding
        for q in range(self.n_qubits):
            # R_y rotations for j = 0 to 4
            for j in range(5):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.ry_offset
                qml.RY(phi=angle, wires=[q])
            # R_x rotations for j = 5 to 7
            for j in range(5, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rotation_scaling * x[feature_index] + self.rx_offset
                qml.RX(phi=angle, wires=[q])
        
        # V: Entanglement Stage
        # Tier 1: CNOT with offset = ent_offset1 (adjacent qubits)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 2: CNOT with offset = ent_offset2 (next-nearest neighbors)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 3: CP layer with ControlledPhaseShift with phase cp_phase at offset = cp_offset (extended global correlations)
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # E_perm: Re-uploading Stage with Cyclic Permutation
        for q in range(self.n_qubits):
            # For j = 0 to 4, apply R_y rotations using permuted index
            for j in range(5):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.ry_offset
                qml.RY(phi=angle, wires=[q])
            # For j = 5 to 7, apply R_x rotations using permuted index
            for j in range(5, 8):
                new_j = (j + self.cyclic_shift) % 8
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * new_j]
                else:
                    feature_index = q + self.n_qubits * new_j
                angle = self.rotation_scaling * x[feature_index] + self.rx_offset
                qml.RX(phi=angle, wires=[q])
