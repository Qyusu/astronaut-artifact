import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional


class AdaptiveGroupedPhaseShiftedDoubleLayerWithExtended3Connectivity(BaseFeatureMap):
    """Adaptive Grouped Phase-Shifted Double-Layer with Extended 3-Connectivity feature map.
    
    This feature map encodes an 80-dimensional input vector partitioned into 10 groups (or in general, n_qubits groups) of 8 features each.
    Each qubit encodes its dedicated group of features.
    
    The circuit structure is as follows:
      1. First Encoding Block:
         For each qubit, for each feature in its group, apply an RZ rotation with angle (π/2)·x followed by an RY rotation with angle π·x.
      2. Intermediate Entanglement Layer (U_int):
         Apply Controlled-Z (CZ) gates in two patterns:
           - Standard ring connectivity: Connect qubit j with qubit (j+1) mod n_qubits.
           - Extended connectivity: Connect qubit j with qubit (j+3) mod n_qubits.
      3. Second Encoding Block:
         For each qubit, first apply a single adaptive phase shift RZ(δ_j), then apply the same set of rotations per feature (RZ then RY) as in the first encoding block.
      4. Final Entanglement Layer (U_final):
         Apply a ring connectivity of CZ gates connecting each qubit with its immediate neighbor.
    
    The overall circuit is given by:
      Φ(x) = U_final { [ ⨂(j=1 to n_qubits) (∏(k=1 to group_size) RZ((π/2)·x_{group_index}) RY(π·x_{group_index}) ) ]
                           · U_int ·
                           [ ⨂(j=1 to n_qubits) ( RZ(δ_j) · ∏(k=1 to group_size) RZ((π/2)·x_{group_index}) RY(π·x_{group_index}) ) ] } |0⟩^(⊗n_qubits),
    where U_int = ∏(j=1 to n_qubits) [ CZ(j, (j+1) mod n_qubits) · CZ(j, (j+3) mod n_qubits) ] and U_final = ∏(j=1 to n_qubits) CZ(j, (j+1) mod n_qubits).
    
    Note:
      - The input x must be an 80-dimensional NumPy array.
      - The number of qubits (n_qubits) must evenly divide 80. For the intended design, n_qubits = 10.
      - The adaptive phase shift parameters δ_j can be provided via the 'delta' hyperparameter. If not provided, they default to 0.
    """

    def __init__(self, n_qubits: int, delta: Optional[np.ndarray] = None) -> None:
        """Initialize the Adaptive Grouped Phase-Shifted Double-Layer with Extended 3-Connectivity feature map.
        
        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80.
            delta (Optional[np.ndarray]): An array of adaptive phase shift parameters δ_j for each qubit. Defaults to an array of zeros.
        
        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits or if the length of delta does not match n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")

        # Determine the number of features per qubit
        self.group_size: int = 80 // self.n_qubits

        # Set adaptive phase shifts δ_j for each qubit; default to zeros if not provided
        if delta is None:
            self.delta = np.zeros(self.n_qubits)
        else:
            if len(delta) != self.n_qubits:
                raise ValueError("The 'delta' parameter must have a length equal to the number of qubits.")
            self.delta = np.array(delta)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Grouped Phase-Shifted Double-Layer with Extended 3-Connectivity feature map.
        
        The circuit performs the following operations:
          1. First Encoding Block: Encode each qubit's group of features with RZ and RY rotations.
          2. Intermediate Entanglement Layer (U_int): Apply CZ gates with standard ring connectivity and extended connectivity (offset of 3).
          3. Second Encoding Block: Apply an adaptive phase shift (RZ with δ_j) on each qubit, followed by the same feature rotations as in the first block.
          4. Final Entanglement Layer (U_final): Apply CZ gates in a ring connectivity pattern.
        
        Args:
            x (np.ndarray): Input data array of shape (80,).
        
        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block -------------------
        # For each qubit, encode its corresponding group of features using RZ then RY rotations.
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RZ rotation: angle = (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])
                # Apply RY rotation: angle = π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])

        # ------------------- Intermediate Entanglement Layer (U_int) -------------------
        # Standard ring connectivity: connect each qubit with its next neighbor
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
        
        # Extended connectivity: connect each qubit with the qubit 3 positions ahead (mod n_qubits)
        for qubit in range(self.n_qubits):
            partner = (qubit + 3) % self.n_qubits
            qml.CZ(wires=[qubit, partner])
        
        # ------------------- Second Encoding Block -------------------
        # For each qubit, first apply the adaptive phase shift RZ(δ_j) and then reapply the feature rotations.
        for qubit in range(self.n_qubits):
            # Apply the adaptive phase shift for qubit j
            qml.RZ(phi=self.delta[qubit], wires=[qubit])
            
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RZ rotation: angle = (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])
                # Apply RY rotation: angle = π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])
        
        # ------------------- Final Entanglement Layer (U_final) -------------------
        # Apply CZ gates in a ring connectivity pattern, connecting each qubit with its immediate neighbor
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
