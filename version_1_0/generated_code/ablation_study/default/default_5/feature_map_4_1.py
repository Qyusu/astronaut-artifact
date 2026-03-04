import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RYRZWithSelectiveGlobalEntanglementMap(BaseFeatureMap):
    """RY-RZ with Selective Global Entanglement Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced feature vector into 8 groups (layers) of 10 features each.
    For each layer on a 10-qubit system, every qubit is encoded by applying an RY rotation followed by an RZ rotation, with
    rotation angles set to π·x and (π/2)·x respectively, where x is the normalized feature value.

    After local encoding, a cyclic entanglement layer is applied via controlled-Z (CZ) gates connecting each qubit to its
    immediate neighbor in a ring topology, thereby inducing robust local correlations.

    Every two layers, additional cross-group entanglement is inserted by pairing qubits from the first half with those in
    the second half using CZ gates, thus integrating mid-range feature correlations.

    Finally, a moderated global entanglement layer is applied which employs selective pairwise controlled-phase (CP)
    gates between complementary qubits (e.g., qubit 0 with qubit 5, 1 with qubit 6, etc.) to capture higher-order
    global correlations.
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 8, 
                 ry_multiplier: float = np.pi, rz_multiplier: float = np.pi/2, 
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the RY-RZ with Selective Global Entanglement Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers (groups). Defaults to 8.
                The feature vector is partitioned into layers * n_qubits features (typically 80).
            ry_multiplier (float, optional): Multiplier for the RY rotation angle. Defaults to π.
            rz_multiplier (float, optional): Multiplier for the RZ rotation angle. Defaults to π/2.
            cp_phase (float, optional): Phase angle for the controlled-phase (CP) gates in the global entanglement layer. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.ry_multiplier: float = ry_multiplier
        self.rz_multiplier: float = rz_multiplier
        self.cp_phase: float = cp_phase
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the RY-RZ with Selective Global Entanglement Map.
        
        The input feature vector x is expected to have a length equal to layers * n_qubits (typically 8 * 10 = 80).
        
        For each layer l (l = 0, ..., 7):
          - For each qubit i (i = 0, ..., 9):
              * Apply an RY rotation with angle = π * x[10*l + i].
              * Apply an RZ rotation with angle = (π/2) * x[10*l + i].
          - Apply a cyclic entanglement layer: connect each qubit to its neighbor in a ring topology using CZ gates.
        
        Every two layers (i.e. for l = 2*m and 2*m+1), after processing both layers,
        apply cross-group entanglement by pairing qubits from the first half (0-4) with those in the second half (5-9).
        
        Finally, a moderated global entanglement layer is applied, using selective controlled-phase (CP) gates
        between complementary qubits (e.g., qubit 0 with 5, 1 with 6, etc.).
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * n_qubits) (typically 80).
        """
        expected_length = self.layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        # Process layers in blocks of two
        num_blocks = self.layers // 2  # For 8 layers, we have 4 blocks
        for m in range(num_blocks):
            # Process two consecutive layers: l = 2*m and l = 2*m+1
            for l in [2 * m, 2 * m + 1]:
                # Apply local rotations for each qubit in the layer
                for qubit in range(self.n_qubits):
                    feature_index = l * self.n_qubits + qubit
                    feature_value = x[feature_index]
                    # Apply RY rotation: angle = π * feature_value
                    qml.RY(phi=self.ry_multiplier * feature_value, wires=[qubit])
                    # Apply RZ rotation: angle = (π/2) * feature_value
                    qml.RZ(phi=self.rz_multiplier * feature_value, wires=[qubit])
                
                # Apply cyclic entanglement: each qubit is entangled with its immediate neighbor in a ring topology
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            
            # After processing two layers, apply cross-group entanglement:
            # Partition qubits into two groups: first half (0-4) and second half (5-9)
            half = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])
        
        # Apply final moderated global entanglement layer via selective CP gates between complementary qubits
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])
