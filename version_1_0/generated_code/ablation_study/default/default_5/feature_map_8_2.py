import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockWisePermutationEnhancedDualAxisMap(BaseFeatureMap):
    """Block-wise Permutation Enhanced Dual-Axis Map feature map.

    This feature map segments an 80-dimensional PCA-reduced feature vector into 4 blocks of 20 features each,
    with each block mapped onto a dedicated 10-qubit register. Encoding within each block occurs in two stages:
      - The first 10 features are embedded via RY rotations with angles equal to 0.91π multiplied by the corresponding
        feature values.
      - The subsequent 10 features are encoded via RZ rotations with angles equal to 0.59π multiplied by the corresponding
        feature values.
    This dual-axis, non-trainable encoding preserves detailed feature information.

    After encoding, a cyclic entanglement layer is applied using controlled-Z (CZ) gates arranged in a ring configuration,
    which establishes strong intra-block correlations. Next, a fixed permutation layer (realized via a sequence of SWAP gates)
    reorders the qubits to diversify inter-qubit interactions. Following the permutation, an alternating cross-block
    entanglement strategy is applied: 
      - For even-indexed blocks, standard pairing is used, i.e. CZ gates are applied between qubits 0–4 and 5–9.
      - For odd-indexed blocks, a shifted pairing is applied, using the pairs [(0,6), (1,7), (2,8), (3,9), (4,5)] (in 0-indexed notation).
    Finally, a global entanglement stage is appended using selective controlled-phase (CP) gates that pair qubits i with i+5
    (for i = 0,…,4), consolidating higher-order correlations across the entire circuit.

    This shallow, fixed-parameter architecture is designed to be noise-resilient on NISQ hardware and can be further
    optimized with hardware-aware calibrations and external error mitigation techniques.
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 4,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Block-wise Permutation Enhanced Dual-Axis Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of blocks (each block encodes 20 features). Defaults to 4 (total 80 features).
            ry_multiplier (float, optional): Multiplier for RY rotations. Defaults to 0.91π.
            rz_multiplier (float, optional): Multiplier for RZ rotations. Defaults to 0.59π.
            cp_phase (float, optional): Phase angle for controlled-phase (CP) gates in the global entanglement stage.
                                        Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.ry_multiplier = ry_multiplier if ry_multiplier is not None else 0.91 * np.pi
        self.rz_multiplier = rz_multiplier if rz_multiplier is not None else 0.59 * np.pi
        self.cp_phase = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block-wise Permutation Enhanced Dual-Axis Map.
        
        The input feature vector x is expected to be a 1D NumPy array of length (layers * 20), typically 80.
        For each block l (l = 0, 1, 2, 3):
          1. Apply the fixed permutation operator P to reorder the qubits.
          2. For each qubit i (0 ≤ i ≤ 9):
             - Apply RY rotation with angle = 0.91π * x[20*l + i]
             - Apply RZ rotation with angle = 0.59π * x[20*l + 10 + i]
          3. Apply a cyclic entanglement layer by connecting each qubit with its neighbor (ring topology).
          4. Apply the cross-block entanglement E_l:
             - If l is even, for i = 0,…,4, apply CZ between qubit i and qubit i+5.
             - If l is odd, apply CZ gates for shifted pairing: (0,6), (1,7), (2,8), (3,9), (4,5).
        Finally, a global entanglement stage is applied using CP gates that pair qubits i and i+5 (for i = 0,…,4).
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * 20) (typically 80).
        """
        expected_length = self.layers * 20
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        # Process each block
        for l in range(self.layers):
            # Apply the fixed permutation operator P
            self._apply_permutation()
            
            # Dual-axis encoding for block l
            for i in range(self.n_qubits):
                ry_index = l * 20 + i
                rz_index = l * 20 + 10 + i
                qml.RY(phi=self.ry_multiplier * x[ry_index], wires=[i])
                qml.RZ(phi=self.rz_multiplier * x[rz_index], wires=[i])
            
            # Cyclic entanglement: apply CZ gates in a ring
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_q])
            
            # Cross-block entanglement E_l
            if l % 2 == 0:
                # Even block: standard pairing (qubits 0-4 with 5-9)
                for i in range(self.n_qubits // 2):
                    qml.CZ(wires=[i, i + self.n_qubits // 2])
            else:
                # Odd block: shifted pairing with pairs: (0,6), (1,7), (2,8), (3,9), (4,5)
                shifted_pairs = [(0, 6), (1, 7), (2, 8), (3, 9), (4, 5)]
                for (a, b) in shifted_pairs:
                    qml.CZ(wires=[a, b])
        
        # Final global entanglement: apply CP gates between complementary qubits (0 with 5, 1 with 6, etc.)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])

    def _apply_permutation(self) -> None:
        """Apply the fixed permutation operator P via a series of SWAP gates.

        This operator reorders the qubits from (0,1,2,3,4,5,6,7,8,9) to (0,2,4,6,8,1,3,5,7,9), thereby
        diversifying inter-qubit interactions across the block.
        """
        qml.SWAP(wires=[1, 2])
        qml.SWAP(wires=[2, 4])
        qml.SWAP(wires=[3, 6])
        qml.SWAP(wires=[4, 8])
        qml.SWAP(wires=[5, 8])
        qml.SWAP(wires=[7, 8])
