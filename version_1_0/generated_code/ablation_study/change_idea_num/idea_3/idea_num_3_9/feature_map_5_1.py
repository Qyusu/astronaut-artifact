import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisFineTunedMapWithCPGlobalEntanglement(BaseFeatureMap):
    """Dual-Axis Fine-Tuned Map with CP Global Entanglement.
    
    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit quantum circuit using a dual-axis
    encoding strategy with a weighted interleaving function. Each qubit is assigned 8 features. Out of these,
    the first 5 features are encoded via R_y rotations and the remaining 3 via R_x rotations, introducing a bias
    that leverages the typically greater expressivity of R_y operations.
    
    The rotations are implemented as follows:
      - For R_y rotations: angle = π * x + π/4,
      - For R_x rotations: angle = π * x + π/6.
    
    The entanglement stage comprises three tiers:
      1. A local entanglement layer using CNOT gates with an offset of 1 (adjacent qubits),
      2. A medium-range entanglement layer using CNOT gates with an offset of 2,
      3. A global entanglement layer using ControlledPhaseShift (CP) gates with an offset of 5 and a phase of π/4.
    
    Finally, the encoding is re-uploaded to reinforce the feature mapping and deepen the quantum Fourier spectrum,
    which can help to moderate the effective Lipschitz constant and improve robustness against perturbations.
    
    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        ry_scaling (float): Scaling factor for R_y rotations (default is π).
        ry_offset (float): Fixed offset for R_y rotations (default is π/4).
        rx_scaling (float): Scaling factor for R_x rotations (default is π).
        rx_offset (float): Fixed offset for R_x rotations (default is π/6).
        ent_offset1 (int): Offset for the first (local) CNOT entanglement layer (default is 1).
        ent_offset2 (int): Offset for the second (medium-range) CNOT entanglement layer (default is 2).
        cp_offset (int): Offset for the CP entanglement layer (default is 5).
        cp_phase (float): Phase for the ControlledPhaseShift gate (default is π/4).
        weight_order (list or None): Optional custom ordering for feature indices. If None, the default interleaving is used:
                                     w(q, j) = q + n_qubits * j.
    """

    def __init__(self, n_qubits: int = 10, ry_scaling: float = np.pi, ry_offset: float = np.pi/4,
                 rx_scaling: float = np.pi, rx_offset: float = np.pi/6,
                 ent_offset1: int = 1, ent_offset2: int = 2, cp_offset: int = 5,
                 cp_phase: float = np.pi/4, weight_order: list = None) -> None:
        """Initialize the Dual-Axis Fine-Tuned Map with CP Global Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            ry_scaling (float, optional): Scaling factor for R_y rotations. Defaults to π.
            ry_offset (float, optional): Offset for R_y rotations. Defaults to π/4.
            rx_scaling (float, optional): Scaling factor for R_x rotations. Defaults to π.
            rx_offset (float, optional): Offset for R_x rotations. Defaults to π/6.
            ent_offset1 (int, optional): Offset for the first (local) CNOT entanglement layer. Defaults to 1.
            ent_offset2 (int, optional): Offset for the second (medium-range) CNOT entanglement layer. Defaults to 2.
            cp_offset (int, optional): Offset for the CP entanglement layer. Defaults to 5.
            cp_phase (float, optional): Phase for the ControlledPhaseShift gate. Defaults to π/4.
            weight_order (list, optional): Custom weighted interleaving order for feature indices.
                                           If None, defaults to w(q, j) = q + n_qubits * j.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.ry_scaling = ry_scaling
        self.ry_offset = ry_offset
        self.rx_scaling = rx_scaling
        self.rx_offset = rx_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.cp_offset = cp_offset
        self.cp_phase = cp_phase
        self.weight_order = weight_order

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Axis Fine-Tuned Map with CP Global Entanglement.
        
        The input x is an 80-dimensional numpy array (normalized to [0, 1]). The features are uniformly interleaved across
        the qubits such that each qubit q (0 ≤ q < 10) is assigned 8 features from indices {q, q+10, ..., q+70}.
        
        For each qubit, the encoding is applied as follows:
          - For j = 0, 1, 2, 3, 4 (5 features):
              * Use R_y rotations with angle = (π * x[feature_index] + π/4).
          - For j = 5, 6, 7 (3 features):
              * Use R_x rotations with angle = (π * x[feature_index] + π/6).
        The feature index is determined by either a custom weight_order or by the default mapping:
              feature_index = q + n_qubits * j.
        
        After the initial encoding, the following entanglement layers are applied:
          1. Local entanglement: CNOT gates with an offset of 1.
          2. Medium-range entanglement: CNOT gates with an offset of 2.
          3. Global entanglement: ControlledPhaseShift gates with an offset of cp_offset (default 5) and phase cp_phase.
        
        The same dual-axis encoding is then re-applied (data re-uploading) to reinforce the feature mapping.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            # Encode first 5 features using R_y rotations
            for j in range(5):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.ry_scaling * x[feature_index] + self.ry_offset
                qml.RY(phi=angle, wires=[q])
            # Encode remaining 3 features using R_x rotations
            for j in range(5, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rx_scaling * x[feature_index] + self.rx_offset
                qml.RX(phi=angle, wires=[q])
        
        # Entanglement Stage
        # Tier 1: Local entanglement using CNOT gates (offset = 1)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 2: Medium-range entanglement using CNOT gates (offset = 2)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 3: Global entanglement using ControlledPhaseShift (CP) gates (offset = cp_offset)
        for q in range(self.n_qubits):
            target = (q + self.cp_offset) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
        
        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            # Re-encode first 5 features using R_y rotations
            for j in range(5):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.ry_scaling * x[feature_index] + self.ry_offset
                qml.RY(phi=angle, wires=[q])
            # Re-encode remaining 3 features using R_x rotations
            for j in range(5, 8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                angle = self.rx_scaling * x[feature_index] + self.rx_offset
                qml.RX(phi=angle, wires=[q])
