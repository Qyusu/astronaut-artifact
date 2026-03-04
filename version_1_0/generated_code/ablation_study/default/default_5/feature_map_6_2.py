import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockWisePermutationWithOptimizedDualAxisMap(BaseFeatureMap):
    """Block-wise Permutation with Optimized Dual-Axis Map feature map.

    This feature map divides an 80-dimensional PCA-reduced feature vector into 4 blocks of 20 features each.
    Each block is encoded on a 10-qubit register using a fixed, non-trainable dual-axis encoding scheme:
      - The first 10 features of a block are embedded via RY rotations with angles equal to 0.88π multiplied by the
        corresponding feature value.
      - The next 10 features are embedded via RZ rotations with angles equal to 0.62π multiplied by the feature value.

    Within each block, a cyclic entanglement layer is applied using CZ gates connecting adjacent qubits in a ring
    topology. This is followed by an alternating cross-block entanglement layer E_l:
      - For even-indexed blocks (l even): standard pairing is used, i.e. CZ gates between qubits (0,5), (1,6), (2,7),
        (3,8), and (4,9).
      - For odd-indexed blocks (l odd): an alternative (shifted) pairing is applied using CZ gates on the pairs
        (0,6), (1,7), (2,8), (3,9), and (4,5).

    After these entangling operations, a fixed permutation layer P is inserted, implemented via a series of SWAP gates,
    which reorders the qubits according to a predetermined pattern (for example, mapping the order
    (0,1,...,9) to (0,2,4,6,8,1,3,5,7,9)).

    Finally, a selective global entanglement stage is applied using controlled-phase (CP) gates that couple complementary
    qubits (i and i+5 for i = 0,...,4), consolidating higher-order correlations across the entire register.

    This linear, non-trainable encoding—combined with fixed entanglement and permutation layers—is designed for
    shallow circuit depth and noise resilience, making it well-suited for NISQ devices.
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 4,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Block-wise Permutation with Optimized Dual-Axis Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            layers (int, optional): Number of blocks (each block encodes 20 features). Defaults to 4 (total 80 features).
            ry_multiplier (float, optional): Multiplier for RY rotation angles. Defaults to 0.88π.
            rz_multiplier (float, optional): Multiplier for RZ rotation angles. Defaults to 0.62π.
            cp_phase (float, optional): Phase angle for Controlled-Phase (CP) gates used in the global entanglement stage.
                                        Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.ry_multiplier: float = ry_multiplier if ry_multiplier is not None else 0.88 * np.pi
        self.rz_multiplier: float = rz_multiplier if rz_multiplier is not None else 0.62 * np.pi
        self.cp_phase: float = cp_phase
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block-wise Permutation with Optimized Dual-Axis Map.
        
        The input feature vector x is expected to be a one-dimensional NumPy array of length (layers * 20),
        which is typically 80. The circuit is constructed block by block, with each block processing 20 features
        on a 10-qubit register.
        
        For each block l (l = 0, 1, 2, 3):
          1. Dual-axis encoding:
             - For each qubit q (q = 0,...,9):
                 * Apply an RY rotation with angle = 0.88π * x[20*l + q].
                 * Apply an RZ rotation with angle = 0.62π * x[20*l + 10 + q].
          2. Apply cyclic entanglement: use CZ gates to connect each qubit q with qubit (q+1) mod 10.
          3. Apply alternating cross-block entanglement E_l:
             - If l is even: for i in 0,...,4, apply CZ between qubit i and qubit i+5.
             - If l is odd: apply CZ gates with shifted pairing: (0,6), (1,7), (2,8), (3,9), (4,5).
          4. Insert a fixed permutation layer P by applying a series of SWAP gates to reorder the qubits
             from (0,1,2,3,4,5,6,7,8,9) to (0,2,4,6,8,1,3,5,7,9).
        
        After processing all blocks, a final global entanglement is applied by using CP gates to couple complementary
        qubits (i and i+5 for i = 0,...,4).
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * 20) (typically 80).
        """
        expected_length = self.layers * 20
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        # Process each block
        for l in range(self.layers):
            # 1. Dual-axis encoding for block l
            for q in range(self.n_qubits):
                # RY rotation using feature at index (20*l + q)
                ry_index = l * 20 + q
                angle_ry = self.ry_multiplier * x[ry_index]
                qml.RY(phi=angle_ry, wires=[q])
                
                # RZ rotation using feature at index (20*l + 10 + q)
                rz_index = l * 20 + 10 + q
                angle_rz = self.rz_multiplier * x[rz_index]
                qml.RZ(phi=angle_rz, wires=[q])
            
            # 2. Cyclic entanglement: apply CZ gates in a ring
            for q in range(self.n_qubits):
                next_q = (q + 1) % self.n_qubits
                qml.CZ(wires=[q, next_q])
            
            # 3. Alternating cross-block entanglement E_l
            if l % 2 == 0:
                # Even-indexed block: standard pairing (0,5), (1,6), (2,7), (3,8), (4,9)
                for i in range(self.n_qubits // 2):
                    qml.CZ(wires=[i, i + self.n_qubits // 2])
            else:
                # Odd-indexed block: shifted pairing (0,6), (1,7), (2,8), (3,9), (4,5)
                shifted_pairs = [(0, 6), (1, 7), (2, 8), (3, 9), (4, 5)]
                for q1, q2 in shifted_pairs:
                    qml.CZ(wires=[q1, q2])
            
            # 4. Fixed permutation layer P: reorder qubits using SWAP gates
            # The permutation aims to map (0,1,2,3,4,5,6,7,8,9) to (0,2,4,6,8,1,3,5,7,9)
            qml.SWAP(wires=[1, 2])
            qml.SWAP(wires=[2, 4])
            qml.SWAP(wires=[3, 6])
            qml.SWAP(wires=[4, 8])
            qml.SWAP(wires=[5, 8])
            qml.SWAP(wires=[7, 8])
        
        # Final global entanglement: apply CP gates between complementary qubits (0,5), (1,6), (2,7), (3,8), (4,9)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])
