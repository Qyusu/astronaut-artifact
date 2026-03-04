import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports (if needed) can be added below this line.


class DualScaleAxisMapWithTripleTierEntanglement(BaseFeatureMap):
    """Dual-Scale Axis Map with Triple-Tier Entanglement.
    
    This feature map implements a dual-scale encoding approach through a weighted interleaving
    scheme that distributes an 80-dimensional PCA-reduced input onto a 10-qubit system. Each qubit
    is assigned 8 features. These are split into two groups based on their variance contributions:
      - The first 4 features (more significant) are encoded via R_y rotations with angles computed as
        (π * x + π/4).
      - The latter 4 features are encoded via R_x rotations with angles computed as ((π/8) * x + π/8).
    
    Following this dual-axis encoding, the circuit applies a three-level entanglement network:
      1. A primary layer of adjacent CNOT gates (offset = 1) to capture local interactions.
      2. A secondary layer of CNOT gates (offset = 2) to introduce next-nearest correlations.
      3. A tertiary layer of CZ gates (offset = 4) to integrate global relationships.
    
    Finally, the encoding layer is re-applied (data re-uploading) to reinforce the classical data embedding in the quantum state.
    
    A weighted interleaving function, w(q, j), determines the mapping of the input features to qubits.
    By default, if no custom ordering is provided, the mapping is defined as:
        w(q, j) = q + n_qubits * j
    for q = 0, ..., 9 and j = 0, ..., 7.
    
    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        weight_order (array-like or None): Custom ordering for feature indices. If None, defaults to standard interleaving.
        ry_scaling (float): Scaling factor for R_y rotations (default is π).
        ry_offset (float): Fixed offset added to R_y rotations (default is π/4).
        rx_scaling (float): Scaling factor for R_x rotations (default is π/8).
        rx_offset (float): Fixed offset added to R_x rotations (default is π/8).
        ent_offset1 (int): Offset for first entanglement layer using CNOT (default is 1).
        ent_offset2 (int): Offset for second entanglement layer using CNOT (default is 2).
        ent_offset3 (int): Offset for third entanglement layer using CZ (default is 4).
    """

    def __init__(self, n_qubits: int = 10, weight_order: list = None,
                 ry_scaling: float = np.pi, ry_offset: float = np.pi/4,
                 rx_scaling: float = np.pi/8, rx_offset: float = np.pi/8,
                 ent_offset1: int = 1, ent_offset2: int = 2, ent_offset3: int = 4) -> None:
        """Initialize the Dual-Scale Axis Map with Triple-Tier Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            weight_order (list, optional): Custom weighted interleaving order for feature indices. If None, defaults to [0, 1, ..., 79] mapped via w(q,j)=q+n_qubits*j.
            ry_scaling (float, optional): Scaling factor for R_y rotations. Defaults to π.
            ry_offset (float, optional): Fixed offset for R_y rotations. Defaults to π/4.
            rx_scaling (float, optional): Scaling factor for R_x rotations. Defaults to π/8.
            rx_offset (float, optional): Fixed offset for R_x rotations. Defaults to π/8.
            ent_offset1 (int, optional): Qubit offset for the primary CNOT entanglement layer. Defaults to 1.
            ent_offset2 (int, optional): Qubit offset for the secondary CNOT entanglement layer. Defaults to 2.
            ent_offset3 (int, optional): Qubit offset for the tertiary CZ entanglement layer. Defaults to 4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.weight_order = weight_order  # If None, default interleaving will be used
        self.ry_scaling = ry_scaling
        self.ry_offset = ry_offset
        self.rx_scaling = rx_scaling
        self.rx_offset = rx_offset
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.ent_offset3 = ent_offset3

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Scale Axis Map with Triple-Tier Entanglement.
        
        The input x is an 80-dimensional NumPy array (normalized to [0, 1]). For each qubit q (0 <= q < n_qubits),
        the 8 features are selected according to the weighted interleaving function w(q, j), where j ranges from 0 to 7.
        
        Encoding on each qubit is performed in two parts:
          - For j = 0, 1, 2, 3 (more significant features):
              Apply an R_y rotation with angle = (π * x + π/4).
          - For j = 4, 5, 6, 7 (less significant features):
              Apply an R_x rotation with angle = ((π/8) * x + π/8).
        
        Following the encoding, a triple-tier entanglement network is applied:
          1. A primary layer of CNOT gates connecting each qubit to (q+1) mod n_qubits.
          2. A secondary layer of CNOT gates connecting each qubit to (q+2) mod n_qubits.
          3. A tertiary layer of CZ gates connecting each qubit to (q+4) mod n_qubits.
        
        Finally, the encoding layer is re-applied (data re-uploading) to reinforce the classical information in the quantum state.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")
        
        # First Encoding Layer
        for q in range(self.n_qubits):
            for j in range(8):
                # Determine feature index using weighted interleaving if provided, else default: q + n_qubits * j
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                
                if j < 4:
                    # More significant features: R_y rotations with angle = π*x + π/4
                    angle = self.ry_scaling * x[feature_index] + self.ry_offset
                    qml.RY(phi=angle, wires=[q])
                else:
                    # Less significant features: R_x rotations with angle = (π/8)*x + π/8
                    angle = self.rx_scaling * x[feature_index] + self.rx_offset
                    qml.RX(phi=angle, wires=[q])
        
        # Triple-Tier Entanglement Stage
        # Tier 1: Primary entanglement using CNOT with offset 1
        for q in range(self.n_qubits):
            target = (q + self.ent_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 2: Secondary entanglement using CNOT with offset 2
        for q in range(self.n_qubits):
            target = (q + self.ent_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Tier 3: Tertiary entanglement using CZ with offset 4
        for q in range(self.n_qubits):
            target = (q + self.ent_offset3) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Second Encoding Layer (Data Re-Uploading)
        for q in range(self.n_qubits):
            for j in range(8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                
                if j < 4:
                    angle = self.ry_scaling * x[feature_index] + self.ry_offset
                    qml.RY(phi=angle, wires=[q])
                else:
                    angle = self.rx_scaling * x[feature_index] + self.rx_offset
                    qml.RX(phi=angle, wires=[q])
