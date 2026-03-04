import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedMicroClusteredIntraLayerEntanglementBiaxialMapWithCalibration(BaseFeatureMap):
    """Enhanced Micro-Clustered Intra-Layer Entanglement Biaxial Map with Calibration.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The 80 input features are uniformly divided into 4 layers (each consisting of 20 features).
    A fixed offline calibration determines constants c_x and c_y that compensate for systematic hardware errors.
    In each layer, the encoding proceeds as follows:
      1. Each qubit undergoes an RX rotation with an angle equal to (c_x * π) times its corresponding feature from
         the first half of the layer (features indices 20*l to 20*l+9).
      2. The 10 qubits are split into two clusters: cluster 1 (qubits 0-4) and cluster 2 (qubits 5-9).
         Within each cluster, a micro-entanglement is executed via a symmetric ring topology:
           For each cluster, CZ gates are applied between adjacent qubits in a cyclic manner (i.e. forming a ring).
      3. After the local entanglement, each qubit undergoes an Ry rotation with an angle equal to (c_y * 0.95π)
         times its corresponding feature from the second half of the layer (features indices 20*l+10 to 20*l+19).
      4. To enhance inter-cluster coherence, a primary bridging CZ gate is applied between qubit 4 and qubit 5.
         Optionally, a secondary bridging CZ gate between qubit 3 and qubit 6 can be applied based on calibration results.

    The overall unitary is given by:
      U(x) = ∏ₗ₌₀³ [ CZ(q4, q5) · (Optional: CZ(q3, q6)) · (E_ring^(l,2) ⊗ E_ring^(l,1)) · (⊗ⱼ₌₀⁹ R_y(c_y·0.95π·x₍₂₀ₗ₊ⱼ₊₁₀₎) R_x(c_x·π·x₍₂₀ₗ₊ⱼ₎)) ],
    where E_ring^(l,1) and E_ring^(l,2) denote the symmetric ring entanglement within clusters 1 and 2, respectively,
    and the quantum kernel is defined as
      K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Parameters:
      n_qubits (int): Number of qubits in the circuit (default: 10).
      num_layers (int): Number of layers to encode features (default: 4, corresponding to 80 features overall).
      c_x (float): Calibration constant for RX rotations (default: 1.0).
      c_y (float): Calibration constant for RY rotations (default: 1.0).
      optional_secondary_bridge (bool): Whether to apply the secondary bridging CZ gate between q3 and q6 (default: False).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 4, c_x: float = 1.0, c_y: float = 1.0, optional_secondary_bridge: bool = False) -> None:
        """Initialize the Enhanced Micro-Clustered Intra-Layer Entanglement Biaxial Map with Calibration.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            num_layers (int): Number of layers (default: 4, yielding 80 features overall).
            c_x (float): Calibration constant for RX rotations (default: 1.0).
            c_y (float): Calibration constant for RY rotations (default: 1.0).
            optional_secondary_bridge (bool): Flag to apply the secondary bridging CZ gate (default: False).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.c_x = c_x
        self.c_y = c_y
        self.optional_secondary_bridge = optional_secondary_bridge

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Micro-Clustered Intra-Layer Entanglement Biaxial Map with Calibration.

        The input feature vector x is assumed to be 80-dimensional (i.e., 4 layers × 20 features per layer).
        For each layer l (l = 0, 1, 2, 3):
          1. Extract a block of 20 features from x (indices 20*l to 20*l+19).
          2. For each qubit j (0 ≤ j < 10):
             - Apply an RX rotation with angle = c_x * π * x[20*l + j].
          3. Execute micro-entanglement within clusters using a symmetric ring topology:
             - For cluster 1 (qubits [0,1,2,3,4]): apply CZ gates between adjacent qubits cyclically.
             - For cluster 2 (qubits [5,6,7,8,9]): apply CZ gates between adjacent qubits cyclically.
          4. For each qubit j (0 ≤ j < 10):
             - Apply an RY rotation with angle = c_y * 0.95 * π * x[20*l + 10 + j].
          5. Apply inter-cluster bridging:
             - Always apply a primary bridging CZ gate between qubit 4 and qubit 5.
             - Optionally, if self.optional_secondary_bridge is True, apply a secondary bridging CZ gate between qubit 3 and qubit 6.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional normalization: ensure features are scaled to [0, 1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Stage 1: Apply RX rotations to all qubits in the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.c_x * np.pi * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            
            # Stage 2: Micro-entanglement within clusters
            # Define clusters
            cluster1 = [0, 1, 2, 3, 4]
            cluster2 = [5, 6, 7, 8, 9]
            # Apply ring entanglement for cluster 1
            for i in range(len(cluster1)):
                next_i = cluster1[(i + 1) % len(cluster1)]
                qml.CZ(wires=[cluster1[i], next_i])
            # Apply ring entanglement for cluster 2
            for i in range(len(cluster2)):
                next_i = cluster2[(i + 1) % len(cluster2)]
                qml.CZ(wires=[cluster2[i], next_i])
            
            # Stage 3: Apply RY rotations to all qubits in the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.c_y * 0.95 * np.pi * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Stage 4: Apply inter-cluster bridging
            # Primary bridging CZ gate between qubit 4 and qubit 5
            qml.CZ(wires=[4, 5])
            # Optional secondary bridging CZ gate between qubit 3 and qubit 6
            if self.optional_secondary_bridge:
                qml.CZ(wires=[3, 6])
