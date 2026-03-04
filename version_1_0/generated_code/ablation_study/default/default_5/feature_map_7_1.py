import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedConsistentEntanglementMap(BaseFeatureMap):
    """Optimized Consistent Entanglement Map feature map.

    This feature map splits an 80-dimensional PCA-reduced feature vector into 8 sequential groups of 10 features,
    each of which is directly encoded onto a 10-qubit register. For each group (or layer), every qubit undergoes
    a dual-axis encoding:
      - An RY rotation with an angle of 0.9π times its corresponding feature value.
      - Immediately followed by an RZ rotation with an angle of 0.6π times the same feature value.
    This encoding preserves the uniqueness of each feature in a linear and non-trainable manner.

    After the rotations in each layer, a cyclic entanglement layer is applied via controlled-Z (CZ) gates connecting
    each qubit with its adjacent neighbor in a ring topology. Then, a consistent entanglement scheme is applied
    where the first half of the qubits (indices 0–4) are always paired with the second half (indices 5–9) using CZ gates.

    Finally, a global entanglement stage is appended using selective controlled-phase (CP) gates between complementary
    qubits (i.e. qubits i and i+5 for i = 0,...,4), which consolidates higher-order correlations across the entire register.
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 8,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Optimized Consistent Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers (each layer encodes 10 features). Defaults to 8,
                                    corresponding to 80 features in total.
            ry_multiplier (float, optional): Multiplier for RY rotations. Defaults to 0.9π.
            rz_multiplier (float, optional): Multiplier for RZ rotations. Defaults to 0.6π.
            cp_phase (float, optional): Phase angle for the controlled-phase (CP) gates in the global entanglement stage.
                                        Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.ry_multiplier: float = ry_multiplier if ry_multiplier is not None else 0.9 * np.pi
        self.rz_multiplier: float = rz_multiplier if rz_multiplier is not None else 0.6 * np.pi
        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Optimized Consistent Entanglement Map.
        
        The input x is expected to be a one-dimensional NumPy array of length (layers * n_qubits),
        which is typically 8 * 10 = 80 elements. For each layer l (l = 0,...,7):
          - Each qubit i (i = 0,...,9) is encoded by applying:
               RY(0.9π * x[10*l + i]) followed by RZ(0.6π * x[10*l + i]).
          - A cyclic entanglement layer is then applied using CZ gates that connect each qubit
            with its adjacent neighbor (in a ring topology).
          - A consistent entanglement scheme is applied by pairing qubits 0–4 with qubits 5–9 via CZ gates.
        Finally, a global entanglement stage is appended with CP gates connecting qubits i and i+5 for i = 0,...,4.
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * n_qubits) (typically 80).
        """
        expected_length = self.layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        # Process each layer individually
        for l in range(self.layers):
            # Dual-axis encoding: RY followed by RZ for each qubit in this layer
            for i in range(self.n_qubits):
                feature_index = l * self.n_qubits + i
                # Apply RY rotation with angle = 0.9π * feature_value
                qml.RY(phi=self.ry_multiplier * x[feature_index], wires=[i])
                # Apply RZ rotation with angle = 0.6π * feature_value
                qml.RZ(phi=self.rz_multiplier * x[feature_index], wires=[i])
            
            # Apply cyclic entanglement: connect each qubit with its neighbor in a ring topology
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_qubit])
            
            # Apply consistent cross-layer entanglement: pair qubits 0–4 with qubits 5–9
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])
        
        # Apply final global entanglement: CP gates between complementary qubits (0 with 5, 1 with 6, etc.)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])
