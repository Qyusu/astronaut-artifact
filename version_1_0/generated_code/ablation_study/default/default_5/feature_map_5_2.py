import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RYRZDualAxisBlockEntanglementMap(BaseFeatureMap):
    """RY-RZ Dual-Axis Block Entanglement Map feature map.

    This feature map divides an 80-dimensional PCA-reduced feature vector into 4 sequential blocks (layers) of 20 features,
    each mapped onto a 10-qubit register. Within each block, dual-axis encoding is performed as follows:
      - The first 10 features are encoded using RY rotations with angles equal to 0.95π times the feature values.
      - The next 10 features are encoded using RZ rotations with angles equal to 0.55π times the feature values.

    After the rotations, a cyclic entanglement layer is applied using CZ gates in a ring configuration to capture local
    intra-block correlations. To address inter-block dependencies, a cascading alternating cross-block entanglement
    layer is applied:
      - For even-indexed blocks, a standard pairing is used by linking qubits 0–4 with qubits 5–9 (i.e., (0,5), (1,6), ..., (4,9)).
      - For odd-indexed blocks, an alternative pairing is employed with the pairs: (0,6), (1,7), (2,8), (3,9), (4,5).

    Finally, a global entanglement stage is applied via selective controlled-phase (CP) gates between complementary qubits
    (i.e., qubits i and i+5 for i = 0,…,4) to integrate higher-order correlations across blocks.

    This design uses a fixed, non-trainable linear encoding strategy that is both explicit and noise-resilient, making it
    suitable for NISQ devices.
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 4,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the RY-RZ Dual-Axis Block Entanglement Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of blocks (each block encodes 20 features). Defaults to 4 (total 80 features).
            ry_multiplier (float, optional): Multiplier for the RY rotation angles. Defaults to 0.95π.
            rz_multiplier (float, optional): Multiplier for the RZ rotation angles. Defaults to 0.55π.
            cp_phase (float, optional): Phase angle for the controlled-phase (CP) gates in the global entanglement stage. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.ry_multiplier: float = ry_multiplier if ry_multiplier is not None else 0.95 * np.pi
        self.rz_multiplier: float = rz_multiplier if rz_multiplier is not None else 0.55 * np.pi
        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the RY-RZ Dual-Axis Block Entanglement Map.
        
        The input x is expected to be a one-dimensional NumPy array of length (layers * 20), typically 80 elements.
        For each block l (l = 0, 1, 2, 3):
          - For each qubit i (i = 0, ..., 9):
              * Apply an RY rotation with angle = 0.95π * x[20*l + i].
              * Apply an RZ rotation with angle = 0.55π * x[20*l + 10 + i].
          - Apply a cyclic entanglement layer using CZ gates arranged in a ring topology (each qubit entangled with its neighbor).
          - Apply a cascading alternating cross-block entanglement layer E_l:
              * If l is even: for i in 0 to 4, apply CZ between qubit i and qubit i+5.
              * If l is odd: apply CZ gates with the pairing: (0,6), (1,7), (2,8), (3,9), (4,5).
        After processing all blocks, a final global entanglement stage is applied by connecting complementary qubits (i and i+5)
        via controlled-phase (CP) gates.
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * 20) (typically 80 elements).
        """
        expected_length = self.layers * 20
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        # Process each block (layer)
        for l in range(self.layers):
            # Dual-axis encoding with RY and RZ rotations
            for qubit in range(self.n_qubits):
                # RY rotation using feature at index (20*l + qubit)
                index_ry = l * 20 + qubit
                angle_ry = self.ry_multiplier * x[index_ry]
                qml.RY(phi=angle_ry, wires=[qubit])
                
                # RZ rotation using feature at index (20*l + 10 + qubit)
                index_rz = l * 20 + 10 + qubit
                angle_rz = self.rz_multiplier * x[index_rz]
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Cyclic entanglement: apply CZ gates in a ring topology
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Cascading alternating cross-block entanglement for block l (E_l)
            if l % 2 == 0:
                # Even-indexed block: standard pairing (0,5), (1,6), (2,7), (3,8), (4,9)
                for i in range(self.n_qubits // 2):
                    qml.CZ(wires=[i, i + self.n_qubits // 2])
            else:
                # Odd-indexed block: alternative pairing (0,6), (1,7), (2,8), (3,9), (4,5)
                alternative_pairs = [(0,6), (1,7), (2,8), (3,9), (4,5)]
                for q1, q2 in alternative_pairs:
                    qml.CZ(wires=[q1, q2])
        
        # Final global entanglement: apply controlled-phase (CP) gates between complementary qubits
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])
