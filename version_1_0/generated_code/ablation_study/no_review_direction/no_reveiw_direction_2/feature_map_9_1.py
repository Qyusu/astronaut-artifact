import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, Dict, Tuple


class EnhancedHybridEntanglementFeatureMap(BaseFeatureMap):
    """
    Enhanced Hybrid Entanglement with 0.94π Scaling and Extended Local Connectivity feature map.

    This feature map design performs the following steps:
      1. Cyclic Permutation: The 80 input features are rearranged via P(i) = (i + 3) mod 80 to evenly redistribute
         high-variance features across the qubit register.
      2. Redundant Encoding: Each of the 80 features is embedded onto two qubits using the mapping
         (i mod 10) and ((i + 1) mod 10), ensuring full representation of the PCA-reduced data.
      3. Variance-Aware Rotations:
         - For feature indices 0 to 24 (features 1–25): a fixed RX rotation is applied.
         - For feature indices 25 to 79 (features 26–80): a cyclic sequence of RX, RY, and RZ rotations is applied.
           In both cases, the rotation angles are scaled by 0.94·π and modulated by the corresponding input value.
      4. Extended Local Entanglement:
         - A local entanglement layer is implemented by first connecting qubits in a ring using CZ gates between
           qubit q and (q+1) mod 10.
         - This is supplemented by additional short-range entanglement links between qubits (q, (q+2) mod 10) and
           (q, (q+5) mod 10), where each additional link is conditionally activated based on pre-determined noise
           calibration indicators.
      5. Global Entanglement:
         - A complete graph of CZ gates is applied across all qubits to integrate high-order correlations.

    An optional normalization factor (N) is mentioned in the design but is omitted here since global scaling
    does not affect measurement probabilities in quantum circuits.

    Note: Although the design is independent of the number of qubits, this implementation is intended to run on a
    10-qubit simulator.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.94 * np.pi,
                 noise_calibration: Optional[Dict[Tuple[int, int], int]] = None) -> None:
        """
        Initialize the Enhanced Hybrid Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. This design is optimized for a 10-qubit system.
            rotation_scale (float, optional): Scaling factor for rotation angles. Default is 0.94·π.
            noise_calibration (Optional[Dict[Tuple[int, int], int]], optional): A dictionary with keys as qubit pair tuples
                (sorted) and values as 0 or 1 indicating whether the additional short-range entanglement (noise calibrations)
                should be applied. If None, all additional entanglement links are activated.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.n_features: int = 80
        self.noise_calibration: Optional[Dict[Tuple[int, int], int]] = noise_calibration

        # Define the cyclic permutation: P(i) = (i+3) mod 80
        self.permutation = np.array([(i + 3) % self.n_features for i in range(self.n_features)])

        # Map each qubit to the list of feature indices that are redundantly encoded on it.
        # Each feature i is encoded on qubit (i mod n_qubits) and qubit ((i+1) mod n_qubits).
        self.qubit_features = {}
        for q in range(self.n_qubits):
            features_for_q = []
            for i in range(self.n_features):
                if (i % self.n_qubits == q) or (((i + 1) % self.n_qubits) == q):
                    features_for_q.append(i)
            features_for_q.sort()
            self.qubit_features[q] = features_for_q

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Enhanced Hybrid Entanglement feature map.

        The circuit applies the following operations:
          1. Redundant encoding with variance-aware rotations using permuted features:
             - The input x is permuted via P(i) = (i+3) mod 80.
             - For each qubit, for every feature index i mapped to it, the rotation angle is computed as
               0.94·π · x[P(i)].
             - For feature indices 0 to 24, an RX rotation is used; for indices 25 to 79, a cyclic pattern (RX, RY, RZ)
               is applied.
          2. Extended Local Entanglement:
             - A CZ gate is applied between each qubit q and (q+1) mod n_qubits (ring connectivity).
             - Additional CZ gates between qubits (q, (q+2) mod n_qubits) and (q, (q+5) mod n_qubits) are
               conditionally applied based on the noise calibration indicators.
          3. Global Entanglement:
             - A complete graph of CZ gates is applied between every distinct pair of qubits.

        Args:
            x (np.ndarray): 80-dimensional input vector with values in the range [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1: Redundant encoding with variance-aware rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Apply the cyclic permutation: use permuted feature index
                permuted_index = self.permutation[feature_index]
                angle = self.rotation_scale * x[permuted_index]

                if feature_index < 25:
                    # For features 1–25 (indices 0 to 24): apply RX rotation
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26–80: apply rotations in a cyclic order among RX, RY, and RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 2: Extended Local Entanglement
        # For each qubit, apply:
        #   - Ring connectivity: always apply CZ between q and (q+1) mod n_qubits
        #   - Additional short-range links: conditionally apply CZ between q and (q+2) mod n_qubits and between q and (q+5) mod n_qubits
        for q in range(self.n_qubits):
            # Ring connectivity
            ring_target = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, ring_target])

            # Additional short-range connection between q and (q+2) mod n_qubits
            target_q1 = (q + 2) % self.n_qubits
            pair1 = tuple(sorted((q, target_q1)))
            if self.noise_calibration is None or self.noise_calibration.get(pair1, 1) == 1:
                qml.CZ(wires=[q, target_q1])

            # Additional short-range connection between q and (q+5) mod n_qubits
            target_q2 = (q + 5) % self.n_qubits
            pair2 = tuple(sorted((q, target_q2)))
            if self.noise_calibration is None or self.noise_calibration.get(pair2, 1) == 1:
                qml.CZ(wires=[q, target_q2])

        # Stage 3: Global Entanglement through a complete graph of CZ gates
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # Note: A normalization factor N is mentioned in the design but is omitted here,
        # as a global scaling factor does not change measurement outcomes in quantum circuits.
