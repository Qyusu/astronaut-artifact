import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FrequentPermutationHybridEntanglementMap(BaseFeatureMap):
    """Frequent Permutation Hybrid Entanglement Map feature map.

    This feature map first optionally normalizes the 80-dimensional PCA-reduced input to standardize its dynamic range.
    The input is then divided into 8 sequential groups (each of 10 features) mapped onto a 10-qubit circuit.
    In each group, every qubit is encoded using a dual-axis rotation:
      - An RY rotation with an angle equal to 0.9π times the normalized feature value,
      - Followed by an RZ rotation with an angle equal to 0.6π times the same value.
    Next, a local cyclic entanglement layer is applied via CZ gates connecting each qubit to its adjacent neighbor in a ring.
    A fixed cross-layer entanglement step then pairs qubits 0–4 with qubits 5–9 consistently.
    To further enhance inter-qubit connectivity without excessive depth, a fixed permutation layer (realized with SWAP gates)
    is inserted after every two groups, reordering the qubits according to a predetermined pattern.
    Moreover, an additional modest entanglement step is applied by connecting the boundary qubits (e.g., CZ between qubit 9 and qubit 0),
    reinforcing inter-group correlations. Finally, a global CP entanglement layer, which pairs qubits i with i+5 (for i = 0,...,4),
    consolidates higher-order correlations across the entire circuit.

    All operations are fixed and non-trainable, and optional external error mitigation techniques (e.g., Bit Flip Tolerance) may
    be applied at the measurement stage to further enhance performance on NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, groups: int = 8,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4, normalize: bool = True,
                 norm_min: float = 0.0, norm_max: float = 1.0) -> None:
        """Initialize the Frequent Permutation Hybrid Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            groups (int, optional): Number of groups. Each group encodes 10 features. Defaults to 8 (total 80 features).
            ry_multiplier (float, optional): Multiplier for RY rotation angles. Defaults to 0.9π.
            rz_multiplier (float, optional): Multiplier for RZ rotation angles. Defaults to 0.6π.
            cp_phase (float, optional): Phase angle for the global controlled-phase (CP) entanglement.
                                        Defaults to π/4.
            normalize (bool, optional): Whether to apply linear normalization to the input features. Defaults to True.
            norm_min (float, optional): Minimum value for normalization. Defaults to 0.0.
            norm_max (float, optional): Maximum value for normalization. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.groups = groups
        self.ry_multiplier = ry_multiplier if ry_multiplier is not None else 0.9 * np.pi
        self.rz_multiplier = rz_multiplier if rz_multiplier is not None else 0.6 * np.pi
        self.cp_phase = cp_phase
        self.normalize = normalize
        self.norm_min = norm_min
        self.norm_max = norm_max

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Frequent Permutation Hybrid Entanglement Map.
        
        The input x should be a 1D numpy array of length (groups * n_qubits), typically 80.
        The procedure processes groups in pairs (total pairs = groups/2). For each pair (indexed by m):
          - For each group l in {2*m, 2*m+1}:
              * For each qubit i (0 to 9):
                  - Apply RY(0.9π * y) and then RZ(0.6π * y), where y is the normalized feature x[l*10 + i].
              * Apply a local cyclic entanglement (ring): for each qubit, apply CZ between qubit i and (i+1) mod 10.
              * Apply consistent cross-layer entanglement: for i in 0..4, apply CZ between qubit i and qubit i+5.
          - After processing the two groups, insert a fixed permutation layer P via SWAP gates,
            then apply an extra CZ gate connecting the boundary qubits (qubit 9 and qubit 0).
        Finally, apply a global entanglement layer using CP gates that pair qubits i with i+5 for i in 0..4.
        
        Args:
            x (np.ndarray): Input feature vector of length (groups * n_qubits) (typically 80).
        """
        expected_length = self.groups * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")

        # Optionally normalize the input features
        if self.normalize:
            if self.norm_max == self.norm_min:
                raise ValueError("norm_max and norm_min cannot be equal for normalization.")
            x = (x - self.norm_min) / (self.norm_max - self.norm_min)

        num_pairs = self.groups // 2
        for m in range(num_pairs):
            for l in [2 * m, 2 * m + 1]:
                # Dual-axis encoding for group l
                for i in range(self.n_qubits):
                    feature_index = l * self.n_qubits + i
                    feature_value = x[feature_index]
                    qml.RY(phi=self.ry_multiplier * feature_value, wires=[i])
                    qml.RZ(phi=self.rz_multiplier * feature_value, wires=[i])
                
                # Local cyclic entanglement: ring topology
                for i in range(self.n_qubits):
                    next_q = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, next_q])
                
                # Consistent cross-layer entanglement: pair qubits 0-4 with 5-9
                for i in range(self.n_qubits // 2):
                    qml.CZ(wires=[i, i + self.n_qubits // 2])
            
            # Fixed permutation layer applied after every 2 groups
            self._apply_permutation()
            
            # Additional entanglement connecting boundary qubits between groups (e.g., qubit 9 and qubit 0)
            qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # Global entanglement: apply CP gates between complementary qubits (0 with 5, 1 with 6, etc.)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])

    def _apply_permutation(self) -> None:
        """Apply a fixed permutation operator using a sequence of SWAP gates.
        
        This permutation reorders the qubits from (0,1,2,3,4,5,6,7,8,9) to (0,2,4,6,8,1,3,5,7,9),
        thereby redistributing qubit roles to enhance inter-qubit connectivity while keeping circuit depth low.
        """
        qml.SWAP(wires=[1, 2])
        qml.SWAP(wires=[2, 4])
        qml.SWAP(wires=[3, 6])
        qml.SWAP(wires=[4, 8])
        qml.SWAP(wires=[5, 8])
        qml.SWAP(wires=[7, 8])
