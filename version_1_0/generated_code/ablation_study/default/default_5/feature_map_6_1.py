import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutationEnhancedAlternatingEntanglementMap(BaseFeatureMap):
    """Permutation Enhanced Alternating Entanglement Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced dataset into 8 sequential groups (layers) on a 10-qubit circuit.
    For each layer, every qubit is locally encoded by applying an RY rotation with an angle of 0.87π times its corresponding
    feature value followed by an RZ rotation with an angle of 0.63π times the same feature value.

    After local encoding, a cyclic entanglement is established via CZ gates connecting adjacent qubits in a ring topology.
    An alternating cross-layer entanglement is then applied: 
      - Even layers (0-indexed even) use a standard pairing, i.e. pairing qubits (0,5), (1,6), (2,7), (3,8), (4,9).
      - Odd layers use a shifted pairing, namely (0,6), (1,7), (2,8), (3,9), (4,5).

    Between every two consecutive layers (grouped into 4 groups of 2 layers), a fixed permutation layer is inserted
    to reorder the qubits according to the pattern:
       (0,1,2,3,4,5,6,7,8,9) → (0,2,4,6,8,1,3,5,7,9).
    This permutation is implemented via a series of SWAP gates. Finally, a global entanglement stage is applied using
    selective controlled-phase (CP) gates between complementary qubits (i.e. qubits i and i+5 for i = 0,…,4).
    
    The overall circuit is non-trainable and follows a fixed linear encoding, optimized for noise resilience and
    balanced entanglement distribution.
    """
    
    def __init__(self, n_qubits: int = 10, layers: int = 8,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4) -> None:
        """Initialize the Permutation Enhanced Alternating Entanglement Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Total number of layers. Must be even; defaults to 8 (yielding 8 layers using 80 features).
            ry_multiplier (float, optional): Rotation multiplier for RY gates. Defaults to 0.87π.
            rz_multiplier (float, optional): Rotation multiplier for RZ gates. Defaults to 0.63π.
            cp_phase (float, optional): Phase angle for the controlled-phase (CP) gates in the global entanglement layer. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        if self.layers % 2 != 0:
            raise ValueError("The number of layers must be even.")
        self.ry_multiplier = ry_multiplier if ry_multiplier is not None else 0.87 * np.pi
        self.rz_multiplier = rz_multiplier if rz_multiplier is not None else 0.63 * np.pi
        self.cp_phase = cp_phase
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permutation Enhanced Alternating Entanglement Map.
        
        The input feature vector x is expected to be a 1D NumPy array of length (layers * n_qubits), typically 80.
        
        The circuit is built in groups of two layers. For each layer l (l = 0,...,7):
          - For each qubit q (q = 0,...,9):
              * Apply an RY rotation with angle = 0.87π * x[10*l + q].
              * Apply an RZ rotation with angle = 0.63π * x[10*l + q].
          - Apply cyclic entanglement by connecting each qubit with its neighbor via CZ gates.
          - Apply alternating cross-layer entanglement E_l:
              * If l is even: for i in 0,...,4, apply CZ between qubit i and qubit i+5.
              * If l is odd: apply CZ with shifted pairing: (0,6), (1,7), (2,8), (3,9), (4,5).
        After processing two consecutive layers (i.e. per group), a fixed permutation layer P is inserted that reorders
        the qubits from (0,1,2,3,4,5,6,7,8,9) to (0,2,4,6,8,1,3,5,7,9) via a series of SWAP gates.
        Finally, a global entanglement stage is applied using CP gates between complementary qubits (i and i+5 for i = 0,…,4).
        
        Args:
            x (np.ndarray): Input feature vector of length (layers * n_qubits) (typically 80).
        """
        expected_length = self.layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")
        
        groups = self.layers // 2  # each group contains 2 layers
        for m in range(groups):
            # Process two consecutive layers: l = 2*m and l = 2*m+1
            for l in [2 * m, 2 * m + 1]:
                # Local dual-axis encoding for each qubit
                for q in range(self.n_qubits):
                    feature_index = l * self.n_qubits + q
                    qml.RY(phi=self.ry_multiplier * x[feature_index], wires=[q])
                    qml.RZ(phi=self.rz_multiplier * x[feature_index], wires=[q])
                
                # Local cyclic entanglement: CZ between adjacent qubits in a ring topology
                for q in range(self.n_qubits):
                    next_q = (q + 1) % self.n_qubits
                    qml.CZ(wires=[q, next_q])
                
                # Alternating cross-layer entanglement E_l
                if l % 2 == 0:
                    # Even layer: standard pairing (0,5), (1,6), (2,7), (3,8), (4,9)
                    for i in range(self.n_qubits // 2):
                        qml.CZ(wires=[i, i + self.n_qubits // 2])
                else:
                    # Odd layer: shifted pairing: (0,6), (1,7), (2,8), (3,9), (4,5)
                    shifted_pairs = [(0, 6), (1, 7), (2, 8), (3, 9), (4, 5)]
                    for q1, q2 in shifted_pairs:
                        qml.CZ(wires=[q1, q2])
            
            # Fixed permutation layer P: reorder qubits from (0,1,2,3,4,5,6,7,8,9) to (0,2,4,6,8,1,3,5,7,9)
            qml.SWAP(wires=[1, 2])
            qml.SWAP(wires=[2, 4])
            qml.SWAP(wires=[3, 6])
            qml.SWAP(wires=[4, 8])
            qml.SWAP(wires=[5, 8])
            qml.SWAP(wires=[7, 8])
        
        # Final global entanglement: apply CP gates between complementary qubits (0,5), (1,6), (2,7), (3,8), (4,9)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])
