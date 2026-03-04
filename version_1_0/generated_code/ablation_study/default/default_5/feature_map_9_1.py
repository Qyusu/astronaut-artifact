import numpy as np
import pennylane as qml

from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockWisePermutationEnhancedDualAxisMap(BaseFeatureMap):
    """Block-wise Permutation Enhanced Dual-Axis Map feature map.

    This feature map segments an 80-dimensional PCA-reduced feature vector into 8 groups of 10 features each,
    with an optional linear normalization applied to standardize the feature dynamic ranges.

    For each group l (l = 0,...,7), each qubit i (i = 0,...,9) is encoded by:
      - An RY rotation with an angle of 0.9π multiplied by the normalized feature value, and
      - An RZ rotation with an angle of 0.6π multiplied by the same normalized feature value.

    Next, a local cyclic entanglement layer is applied using CZ gates connecting each qubit to its neighbor in a ring topology.
    Then, a consistent cross-layer entanglement layer pairs qubits 0–4 with qubits 5–9 within each group.

    After processing each group, a fixed permutation layer (implemented via SWAP gates) is inserted after every four groups,
    which redistributes the qubit roles (e.g., mapping the order (0,1,...,9) to (0,2,4,6,8,1,3,5,7,9)).

    Finally, a global entanglement stage applies selective CP gates that pair qubits i with i+5 (for i = 0,...,4),
    consolidating higher-order correlations.

    This non-trainable, fixed-parameter circuit is designed for low-depth and noise resilience on NISQ devices.
    """

    def __init__(self, n_qubits: int = 10, groups: int = 8,
                 ry_multiplier: float = None, rz_multiplier: float = None,
                 cp_phase: float = np.pi/4,
                 normalize: bool = True, norm_min: float = 0.0, norm_max: float = 1.0) -> None:
        """Initialize the Block-wise Permutation Enhanced Dual-Axis Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            groups (int, optional): Number of groups. Each group uses 10 features. Defaults to 8 (total 80 features).
            ry_multiplier (float, optional): Multiplier for RY rotation angles. Defaults to 0.9π.
            rz_multiplier (float, optional): Multiplier for RZ rotation angles. Defaults to 0.6π.
            cp_phase (float, optional): Phase angle for the Controlled-Phase (CP) gates in the global entanglement stage. Defaults to π/4.
            normalize (bool, optional): Whether to linearly normalize the input features. Defaults to True.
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
        """Construct the quantum circuit for the Block-wise Permutation Enhanced Dual-Axis Map.

        The input x should be a 1D NumPy array of length (groups * n_qubits), typically 80.

        For each group l (l = 0,...,groups-1):
          1. (Optional) Normalize each feature: y = N(x) = (x - norm_min) / (norm_max - norm_min).
          2. For each qubit i, apply:
                RY(0.9π * y[10*l + i]) followed by RZ(0.6π * y[10*l + i]).
          3. Apply a cyclic entanglement layer using CZ gates connecting qubit i with qubit (i+1 mod n_qubits).
          4. Apply a consistent cross-layer entanglement layer by pairing qubits 0–4 with qubits 5–9.
          5. After every four groups, apply a fixed permutation operator P via SWAP gates.

        Finally, apply a global entanglement stage using CP gates pairing qubits i with i+5 (for i = 0,...,4).

        Args:
            x (np.ndarray): Input feature vector of length (groups * n_qubits) (typically 80).
        """
        expected_length = self.groups * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")

        # Optionally normalize the input features
        if self.normalize:
            # Avoid division by zero in case norm_max equals norm_min
            if self.norm_max == self.norm_min:
                raise ValueError("norm_max and norm_min cannot be equal for normalization.")
            x = (x - self.norm_min) / (self.norm_max - self.norm_min)

        # Process each group
        for l in range(self.groups):
            # For each qubit in the current group, apply dual-axis encoding
            for i in range(self.n_qubits):
                feature_index = l * self.n_qubits + i
                feature_value = x[feature_index]
                qml.RY(phi=self.ry_multiplier * feature_value, wires=[i])
                qml.RZ(phi=self.rz_multiplier * feature_value, wires=[i])

            # Apply cyclic entanglement within the group (ring topology)
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_q])

            # Apply consistent cross-layer entanglement within the group: pair qubits 0-4 with 5-9
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])

            # After every four groups, apply the fixed permutation operator P
            if (l + 1) % 4 == 0:
                self._apply_permutation()

        # Global entanglement stage: apply CP gates between complementary qubits (0 with 5, 1 with 6, etc.)
        for i in range(self.n_qubits // 2):
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, i + self.n_qubits // 2])

    def _apply_permutation(self) -> None:
        """Apply the fixed permutation operator P via a series of SWAP gates.

        This permutation reorders the qubits from (0,1,2,3,4,5,6,7,8,9) to (0,2,4,6,8,1,3,5,7,9), thereby redistributing
        qubit roles to enhance inter-qubit interactions across blocks.
        """
        qml.SWAP(wires=[1, 2])
        qml.SWAP(wires=[2, 4])
        qml.SWAP(wires=[3, 6])
        qml.SWAP(wires=[4, 8])
        qml.SWAP(wires=[5, 8])
        qml.SWAP(wires=[7, 8])
