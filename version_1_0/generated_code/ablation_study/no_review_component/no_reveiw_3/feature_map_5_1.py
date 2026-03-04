import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedOverlapCompositeEntanglementMap(BaseFeatureMap):
    """
    Enhanced Overlap Composite Entanglement Map feature map.

    This feature map implements the following stages:
      Stage 1:
        - For each qubit, an overlapping block of 16 features is assigned using the indexing
          function h(j,k) = ((j-1)*8 + k) mod 80 (with j = 1,...,10 and k = 1,...,16). In code,
          qubit index j is taken as 0-indexed and h is computed as ((j * 8) + (k-1)) mod 80.
        - Each assigned feature is encoded by applying an R_y rotation with angle π·x followed by
          an R_z rotation with angle (π/2)·x.

      Local Entanglement Stage:
        - Controlled-Z (CZ) gates are applied between adjacent qubits (i.e., between qubit i and i+1)
          to capture fine-grained correlations.

      Stage 2:
        - The same overlapping features are re-encoded for each qubit, but now using an R_y
          rotation with angle (π/3)·x followed by an R_z rotation with angle (π/4)·x, introducing
          complementary phase perspectives.

      Global Entanglement Stage:
        - A final global entanglement layer is applied using controlled phase (ControlledPhaseShift)
          gates arranged in a ring topology (i.e., each qubit is entangled with its neighbor, and the
          last qubit is entangled with the first).

    Hyperparameters:
      global_phase (float): The phase angle used in the final global entanglement layer's controlled-phase
                            gates. Defaults to π/4.

    Note:
      The input x is an 80-dimensional NumPy array with values normalized to [0.0, 1.0].
    """

    def __init__(self, n_qubits: int, global_phase: float = np.pi / 4) -> None:
        """Initialize the Enhanced Overlap Composite Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits. In this design, the 80-dimensional input is distributed
                            over these qubits using an overlapping scheme. Typically, n_qubits = 10.
            global_phase (float, optional): Phase angle for the final global entanglement layer. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.global_phase: float = global_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Overlap Composite Entanglement Map.

        The circuit is built in the following stages:
          1. Stage 1 (Initial Encoding):
             For each qubit j (0-indexed), assign an overlapping block of 16 features using
             the mapping h(j,k) = ((j * 8) + (k-1)) mod 80 for k = 1,...,16, and encode each feature by
             applying R_y and R_z rotations with angles π·x and (π/2)·x respectively.
          2. Local Entanglement Layer:
             Apply Controlled-Z (CZ) gates between each pair of adjacent qubits.
          3. Stage 2 (Re-encoding):
             For each qubit, re-encode the same set of 16 features with R_y and R_z rotations having
             angles (π/3)·x and (π/4)·x respectively.
          4. Global Entanglement Layer:
             Apply controlled-phase gates in a ring topology, entangling qubit i with qubit (i+1) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        num_features: int = 16   # Number of features assigned per qubit in the overlapping block
        total_features: int = 80 # Total number of features in the input
        
        # Stage 1: Initial Encoding
        for qubit in range(self.n_qubits):
            for k in range(1, num_features + 1):
                # Compute the feature index using the overlapping assignment function:
                # h(j,k) = ((j-1)*8 + k) mod 80, where j = qubit+1 and k = 1,...,16
                feature_index: int = ((qubit * 8) + (k - 1)) % total_features
                value: float = x[feature_index]
                
                # Apply R_y rotation with angle π * x
                qml.RY(phi=np.pi * value, wires=[qubit])
                
                # Apply R_z rotation with angle (π/2) * x
                qml.RZ(phi=(np.pi / 2) * value, wires=[qubit])
        
        # Local Entanglement Layer: Apply Controlled-Z gates between adjacent qubits
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        
        # Stage 2: Re-encoding with complementary rotations
        for qubit in range(self.n_qubits):
            for k in range(1, num_features + 1):
                feature_index: int = ((qubit * 8) + (k - 1)) % total_features
                value: float = x[feature_index]
                
                # Apply R_y rotation with angle (π/3) * x
                qml.RY(phi=(np.pi / 3) * value, wires=[qubit])
                
                # Apply R_z rotation with angle (π/4) * x
                qml.RZ(phi=(np.pi / 4) * value, wires=[qubit])
        
        # Global Entanglement Layer: Apply controlled-phase gates in a ring topology
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, next_qubit])
