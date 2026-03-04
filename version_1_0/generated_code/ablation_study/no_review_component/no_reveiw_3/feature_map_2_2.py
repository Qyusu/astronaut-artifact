import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HadamardMixedLocalEncodingMap(BaseFeatureMap):
    """Hadamard-Mixed Local Encoding Map feature map.

    This feature map first applies Hadamard gates to all qubits to create a uniform superposition.
    The 80-dimensional classical feature vector (from PCA-reduced MNIST data) is segmented into n_qubits groups, with each group containing 8 features
    (for a 10-qubit system, 80/10 = 8). For every qubit, a series of RY rotations (with angles π×feature) followed by RZ rotations (with angles (π/2)×feature)
    is applied, thereby encoding the classical information into rotations on the qubits. 
    
    After local encoding, a mixer entanglement layer is applied using a two-phase bipartite strategy:
      - Phase 1: Couples adjacent qubits in disjoint pairs (e.g., qubits 0–1, 2–3, 4–5, ...).
      - Phase 2: Interleaves the previous pairing by connecting cross pairs (e.g., qubits 1–2, 3–4, ..., and wraps around by connecting the last qubit with the first).
    A fixed mixer phase (default π/8) is used in the ControlledPhaseShift gates to introduce minor fixed-phase corrections for improved noise resilience.

    Hyperparameters:
      r_y (float): Multiplier for RY rotations (default π).
      r_z (float): Multiplier for RZ rotations (default π/2).
      mixer_phase (float): Fixed phase angle for the mixer entanglement layer (default π/8).
    """

    def __init__(self, n_qubits: int, r_y: float = np.pi, r_z: float = np.pi/2, mixer_phase: float = np.pi/8) -> None:
        """Initialize the HadamardMixedLocalEncodingMap feature map.

        Args:
            n_qubits (int): Number of qubits.
            r_y (float, optional): Multiplier for RY rotations. Defaults to np.pi.
            r_z (float, optional): Multiplier for RZ rotations. Defaults to np.pi/2.
            mixer_phase (float, optional): Phase angle for mixer entanglement. Defaults to np.pi/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.r_y: float = r_y
        self.r_z: float = r_z
        self.mixer_phase: float = mixer_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hadamard-Mixed Local Encoding Map.

        The process is as follows:
          1. Apply Hadamard gates on all qubits, setting them into a uniform superposition.
          2. Segment the 80-dimensional input vector into n_qubits groups (each with group_size features; for 10 qubits, group_size = 8).
          3. For each qubit, for every feature in its assigned group, apply an RY rotation (angle = π×feature) followed by an RZ rotation (angle = (π/2)×feature).
          4. Implement a two-phase mixer entanglement layer:
             Phase 1: Entangle disjoint adjacent qubit pairs: (0,1), (2,3), (4,5), ...
             Phase 2: Entangle cross pairs: (1,2), (3,4), ..., with an additional wrap-around pair (n_qubits-1, 0).
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Step 1: Apply Hadamard gate to all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Local encoding
        group_size: int = len(x) // self.n_qubits  # Expecting 80/10 = 8 for a 10-qubit system
        for q in range(self.n_qubits):
            features: np.ndarray = x[q * group_size:(q + 1) * group_size]
            # For each feature in the group, apply RY then RZ rotations
            for feature in features:
                # RY rotation with angle = π * feature
                qml.RY(phi=self.r_y * feature, wires=[q])
                # RZ rotation with angle = (π/2) * feature
                qml.RZ(phi=self.r_z * feature, wires=[q])
        
        # Step 3: Mixer entanglement layer
        # Phase 1: Couple adjacent qubits in disjoint pairs: (0,1), (2,3), ...
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                qml.CZ(wires=[i, i + 1])
        
        # Phase 2: Interleaved coupling: (1,2), (3,4), ..., and wrap-around (n_qubits-1, 0)
        for i in range(1, self.n_qubits - 1, 2):
            qml.ControlledPhaseShift(phi=self.mixer_phase, wires=[i, i + 1])
        if self.n_qubits > 1:
            qml.ControlledPhaseShift(phi=self.mixer_phase, wires=[self.n_qubits - 1, 0])
