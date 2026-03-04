import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridWeightedInterleavedMapWithTwoTierEntanglement(BaseFeatureMap):
    """Hybrid Weighted Interleaved Map with Two-Tier Entanglement.
    
    This feature map maps an 80-dimensional normalized input into a 10-qubit quantum circuit using a hybrid
    weighted interleaving function that mildly prioritizes high-variance features while largely preserving a
    uniform distribution. On each qubit, the encoding consists of:
      - A fixed RX rotation with angle π/6, which introduces a deliberate phase bias.
      - An RY rotation with an angle equal to π multiplied by the corresponding feature value, thereby
        linearly encoding the data.
    The ordering of the features is determined by a hybrid weighted assignment function w(q, j).
    A two-tier entanglement stage is then applied:
      - First, CNOT gates with an offset of 1 are used to couple adjacent qubits (local interactions).
      - Second, CNOT gates with an offset of 2 couple qubits two apart (medium-range interactions).
    Finally, the initial encoding is re-applied (data re-uploading) to reinforce the embedded information,
    enhancing the overall kernel robustness.
    
    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        fixed_rx_angle (float): Fixed rotation angle for RX gates (default is π/6).
        ry_scaling (float): Scaling factor for RY rotations (default is π).
        ent_offset1 (int): Offset for the first (local) CNOT entanglement layer (default is 1).
        ent_offset2 (int): Offset for the second (medium-range) CNOT entanglement layer (default is 2).
        weight_order (list or None): Optional custom ordering for feature indices. If None, the default mapping
                                     w(q, j) = q + n_qubits * j is used.
    """

    def __init__(self, n_qubits: int = 10, fixed_rx_angle: float = np.pi/6, ry_scaling: float = np.pi,
                 ent_offset1: int = 1, ent_offset2: int = 2, weight_order: list = None) -> None:
        """Initialize the Hybrid Weighted Interleaved Map with Two-Tier Entanglement.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            fixed_rx_angle (float, optional): Fixed RX rotation angle (in radians). Defaults to π/6.
            ry_scaling (float, optional): Scaling factor for RY rotations (in radians). Defaults to π.
            ent_offset1 (int, optional): Offset for the first CNOT entanglement layer. Defaults to 1.
            ent_offset2 (int, optional): Offset for the second CNOT entanglement layer. Defaults to 2.
            weight_order (list, optional): Custom weighted interleaving order for feature indices. If None, defaults to
                                           standard interleaving (w(q, j) = q + n_qubits * j).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.fixed_rx_angle = fixed_rx_angle
        self.ry_scaling = ry_scaling
        self.ent_offset1 = ent_offset1
        self.ent_offset2 = ent_offset2
        self.weight_order = weight_order

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Weighted Interleaved Map with Two-Tier Entanglement.
        
        The input x is an 80-dimensional numpy array (normalized to [0, 1]). For each qubit q (0 ≤ q < n_qubits),
        the features are selected using the hybrid weighted interleaving function:
            - If a custom weight_order is provided, then feature_index = weight_order[q + n_qubits * j] for j = 0,...,7.
            - Otherwise, feature_index = q + n_qubits * j.
        For each selected feature:
            - Apply an RX rotation with a fixed angle (π/6).
            - Apply an RY rotation with angle = π * x[feature_index].
        After this encoding layer, two tiers of entanglement are applied:
            1. Local entanglement: CNOT gates with an offset of 1 (coupling adjacent qubits).
            2. Medium-range entanglement: CNOT gates with an offset of 2 (coupling qubits two apart).
        Finally, the encoding layer is repeated (data re-uploading) to reinforce the data embedding.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        # First Encoding Layer
        for q in range(self.n_qubits):
            for j in range(8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                qml.RX(phi=self.fixed_rx_angle, wires=[q])
                qml.RY(phi=self.ry_scaling * x[feature_index], wires=[q])

        # Two-Tier Entanglement Stage
        # Tier 1: Local entanglement using adjacent CNOT gates (offset = 1)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Tier 2: Medium-range entanglement using CNOT gates (offset = 2)
        for q in range(self.n_qubits):
            target = (q + self.ent_offset2) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Second Encoding Layer (Data Re-uploading)
        for q in range(self.n_qubits):
            for j in range(8):
                if self.weight_order is not None:
                    feature_index = self.weight_order[q + self.n_qubits * j]
                else:
                    feature_index = q + self.n_qubits * j
                qml.RX(phi=self.fixed_rx_angle, wires=[q])
                qml.RY(phi=self.ry_scaling * x[feature_index], wires=[q])
