import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleTierOverlapEntanglementMap(BaseFeatureMap):
    """Triple-Tier Overlap Entanglement Map feature map.

    In this feature map, the 80-dimensional input vector is encoded onto 10 qubits via an overlapping assignment.
    For qubit j (with j = 1,...,10), 16 features are selected using the modulo index function:
        h(j, k) = ((j - 1) * 8 + k) mod 80,  for k = 1,...,16.
    The first 8 selected features are embedded with RY rotations with angles π·x and the next 8 features are embedded
    with RZ rotations with angles (π/2)·x. This overlapping assignment ensures that neighboring qubits share 8 features.

    After the single-qubit encodings, three entanglement layers are applied in succession:
      1. Tier 1 (Local): Controlled-Z (CZ) gates are applied between adjacent qubits to capture fine-grained local correlations.
      2. Tier 2 (Intermediate): Controlled-phase gates are applied between qubits two positions apart to enhance intermediate-range interactions.
      3. Tier 3 (Global): A global entanglement layer is implemented using a star connectivity, with qubit 0 as a central bus connecting to all other qubits.
         This provides global interconnection and improves robustness against noise via hardware-aware optimizations.
         
    Hyperparameters:
      r_y         (float): Scaling factor for RY rotations; default is π.
      r_z         (float): Scaling factor for RZ rotations; default is π/2.
      next_phase  (float): Phase angle for the controlled-phase gate in Tier 2; default is π/4.
      global_phase(float): Phase angle for the global entanglement (Tier 3); default is π/6.
    """

    def __init__(
        self,
        n_qubits: int,
        r_y: float = np.pi,
        r_z: float = np.pi / 2,
        next_phase: float = np.pi / 4,
        global_phase: float = np.pi / 6
    ) -> None:
        """Initialize the Triple-Tier Overlap Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the given hardware execution).
            r_y (float, optional): Scaling factor for RY rotations. Defaults to np.pi.
            r_z (float, optional): Scaling factor for RZ rotations. Defaults to np.pi/2.
            next_phase (float, optional): Phase angle for the controlled-phase gate in Tier 2. Defaults to np.pi/4.
            global_phase (float, optional): Phase angle for the global entanglement layer in Tier 3. Defaults to np.pi/6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.r_y: float = r_y
        self.r_z: float = r_z
        self.next_phase: float = next_phase
        self.global_phase: float = global_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Triple-Tier Overlap Entanglement Map.

        Encoding Stage:
          For each qubit (indexed by q, where q = 0,..., n_qubits-1 corresponding to j = q+1), 16 features are selected via:
              index = ((q * 8) + (k + 1)) mod 80,  for k = 0,...,15.
          The first 8 features (k = 0,...,7) are encoded using RY rotations with angle = π * x[index].
          The next 8 features (k = 8,...,15) are encoded using RZ rotations with angle = (π/2) * x[index].

        Entanglement Stage (Three Tiers):
          Tier 1 (Local): Apply CZ gates between adjacent qubits: (0,1), (1,2), ..., (n_qubits-2, n_qubits-1).
          Tier 2 (Intermediate): Apply controlled-phase gates between qubits two positions apart whenever possible (i.e., for qubit q, if q+2 < n_qubits).
          Tier 3 (Global): Apply a global entanglement layer using a star connectivity, where qubit 0 acts as a bus connected to all other qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Single-qubit encoding with overlapping assignments
        for q in range(self.n_qubits):
            for k in range(16):
                # Compute the feature index using modulo arithmetic
                feature_index: int = ((q * 8) + (k + 1)) % len(x)
                if k < 8:
                    # First 8 features encoded with RY rotations (angle = π * x)
                    qml.RY(phi=self.r_y * x[feature_index], wires=[q])
                else:
                    # Next 8 features encoded with RZ rotations (angle = (π/2) * x)
                    qml.RZ(phi=self.r_z * x[feature_index], wires=[q])
        
        # Tier 1: Local entanglement using controlled-Z gates between adjacent qubits
        for q in range(self.n_qubits - 1):
            qml.CZ(wires=[q, q + 1])
        
        # Tier 2: Intermediate-range entanglement using controlled-phase gates between qubits two positions apart
        for q in range(self.n_qubits):
            if (q + 2) < self.n_qubits:
                qml.ControlledPhaseShift(phi=self.next_phase, wires=[q, q + 2])
        
        # Tier 3: Global entanglement layer using a star connectivity (qubit 0 as the central bus)
        for q in range(1, self.n_qubits):
            qml.ControlledPhaseShift(phi=self.global_phase, wires=[0, q])
