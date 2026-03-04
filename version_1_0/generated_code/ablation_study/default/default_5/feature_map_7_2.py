import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridBlockWiseConsistentMap(BaseFeatureMap):
    """Hybrid Block-Wise Consistent Map feature map.

    This feature map divides an 80-dimensional PCA-reduced feature vector into 4 blocks of 20 features,
    each mapped onto a dedicated 10-qubit register. Within each block, encoding is performed in two stages:
      - The first 10 features are embedded via RY rotations with angles equal to 0.9π times the feature values.
      - The next 10 features are embedded via RZ rotations with angles equal to 0.6π times the feature values.
    This dual-axis (non-trainable, linear) encoding preserves detailed feature information.

    Following the rotations in each block, a cyclic entanglement layer is applied using controlled-Z (CZ) gates
    arranged in a ring topology, connecting each qubit with its adjacent neighbor.

    Next, a consistent cross-block entanglement layer is applied by pairing the first half of the qubits (indices 0-4)
    with the second half (indices 5-9) via CZ gates, ensuring uniform inter-block correlations.

    Finally, a global entanglement stage is appended using selective controlled-phase (CP) gates that pair
    complementary qubits (i.e. qubit i with qubit i+5 for i = 0,...,4), consolidating higher-order, long-range
    correlations.

    The overall operation is given by:

      U(x) = ∏_{l=0}^{3} { ( ⨂_{i=1}^{10} [ R_Y(0.9π·x_{20l+i}) R_Z(0.6π·x_{20l+10+i}) ] )
               · ( ∏_{i=1}^{10} CZ_{i,(i mod 10)+1} ) · ( ∏_{i=1}^{5} CZ_{i,i+5} ) }
               · ( ∏_{i=1}^{5} CP_{i,i+5} )

    where the indices are 1-indexed in the formula and are converted appropriately for 0-indexed Python implementation.
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 4,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Hybrid Block-Wise Consistent Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of blocks (each block encodes 20 features).
                                    Defaults to 4 (for a total of 80 features).
            ry_multiplier (float, optional): Multiplier for RY rotation angles. Defaults to 0.9π.
            rz_multiplier (float, optional): Multiplier for RZ rotation angles. Defaults to 0.6π.
            cp_phase (float, optional): Phase angle for CP gates in the global entanglement stage. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.ry_multiplier = ry_multiplier if ry_multiplier is not None else 0.9 * np.pi
        self.rz_multiplier = rz_multiplier if rz_multiplier is not None else 0.6 * np.pi
        self.cp_phase = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Block-Wise Consistent Map.
        
        The input x is expected to be a one-dimensional numpy array of length (layers * 20).
        Typically, for 4 blocks, x should have 80 elements.
        
        For each block l (l = 0, 1, 2, 3):
          1. Dual-axis encoding:
             - For qubit i (i = 0,...,9):
                  * Apply RY rotation with angle = 0.9π * x[20*l + i]
                  * Apply RZ rotation with angle = 0.6π * x[20*l + 10 + i]
          2. Cyclic entanglement: Apply CZ gates connecting each qubit i with qubit (i+1) mod n_qubits.
          3. Consistent cross-block entanglement: Pair qubits 0-4 with qubits 5-9 using CZ gates.
        
        After processing all blocks, a global entanglement layer is applied using CP gates that pair
        qubits i and i+5 for i = 0,...,4.
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * 20) (typically 80).
        """
        expected_length = self.layers * 20
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        # Process each block (layer)
        for l in range(self.layers):
            # Dual-axis encoding for block l
            for i in range(self.n_qubits):
                # RY rotation using the first 10 features of the block
                ry_index = l * 20 + i
                qml.RY(phi=self.ry_multiplier * x[ry_index], wires=[i])
                
                # RZ rotation using the next 10 features of the block
                rz_index = l * 20 + 10 + i
                qml.RZ(phi=self.rz_multiplier * x[rz_index], wires=[i])
            
            # Cyclic entanglement: connect each qubit with its adjacent neighbor (ring topology)
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_qubit])
            
            # Consistent cross-block entanglement: pair qubits 0-4 with qubits 5-9
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])
        
        # Global entanglement stage: apply CP gates between complementary qubits (0 with 5, 1 with 6, etc.)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])
