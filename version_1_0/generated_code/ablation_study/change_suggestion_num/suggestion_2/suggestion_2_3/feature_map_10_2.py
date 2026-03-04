import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DiscretePhaseOptimizedDoubleLayerWithHybridExtendedConnectivity(BaseFeatureMap):
    """Discrete Phase-Optimized Double-Layer with Hybrid Extended Connectivity feature map.
    
    This feature map encodes an 80-dimensional input vector by partitioning it into 10 groups (or, in general, n_qubits groups) of 8 features each.
    
    The circuit is constructed as follows:
      1. First Encoding Block:
         For each qubit, for each feature in its assigned group, apply an RZ rotation with angle (π/2)·x followed by an RY rotation with angle π·x.
      2. Intermediate Entanglement Layer (U_int):
         For each qubit j, apply a baseline CZ gate connecting qubit j with its immediate neighbor (j+1 mod n_qubits).
         Then, apply an additional CZ gate determined by the qubit index:
           - For even-indexed qubits (j % 2 == 0): connect qubit j with qubit (j+2) mod n_qubits.
           - For odd-indexed qubits (j % 2 == 1): connect qubit j with qubit (j+3) mod n_qubits.
      3. Second Encoding Block:
         For each qubit, first apply an extra phase shift:
           - If the qubit is even-indexed, apply RZ(δ_even).
           - If the qubit is odd-indexed, apply RZ(δ_odd).
         Then, for each feature in its group, apply the same sequential rotations as in the first block, i.e., an RZ rotation with angle (π/2)·x followed by an RY rotation with angle π·x.
      4. Final Entanglement Layer (U_final):
         Apply a final ring connectivity by applying CZ gates between each qubit and its immediate neighbor (j+1 mod n_qubits).
    
    The overall unitary transformation is given by:
      Φ(x) = U_final { [⊗₍j₌₁₎^(n_qubits) ∏₍k₌₁₎^(group_size) RZ((π/2)·x) RY(π·x)] · U_int · [⊗₍j₌₁₎^(n_qubits) (RZ(δ'_j)  ∏₍k₌₁₎^(group_size) RZ((π/2)·x) RY(π·x))] } |0⟩^(⊗n_qubits),
    where δ'_j = δ_even for even-indexed qubits and δ'_j = δ_odd for odd-indexed qubits.
    
    Note:
      - The input x must be an 80-dimensional NumPy array.
      - n_qubits must be a divisor of 80 (for the intended design, n_qubits = 10).
      - The phase shifts δ_even and δ_odd are hyperparameters determined offline (default to 0.0 if not provided).
    """

    def __init__(self, n_qubits: int, delta_even: float = 0.0, delta_odd: float = 0.0) -> None:
        """Initialize the Discrete Phase-Optimized Double-Layer with Hybrid Extended Connectivity feature map.
        
        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80.
            delta_even (float): Phase shift for even-indexed qubits. Default is 0.0.
            delta_odd (float): Phase shift for odd-indexed qubits. Default is 0.0.
        
        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")

        # Determine the number of features per qubit
        self.group_size: int = 80 // self.n_qubits
        
        # Set the discrete phase shifts for even and odd indexed qubits
        self.delta_even: float = delta_even
        self.delta_odd: float = delta_odd

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Discrete Phase-Optimized Double-Layer with Hybrid Extended Connectivity feature map.
        
        The circuit applies the following operations in order:
          1. First Encoding Block: For each qubit, sequentially apply RZ and RY rotations for each feature in its group.
          2. Intermediate Entanglement Layer (U_int):
             Apply CZ gates for baseline ring connectivity and additional hybrid extended connectivity.
          3. Second Encoding Block: For each qubit, apply an extra phase shift (RZ) based on its index (even or odd), then reapply the feature rotations.
          4. Final Entanglement Layer (U_final): Apply CZ gates in a ring connectivity pattern.
        
        Args:
            x (np.ndarray): Input data array of shape (80,).
        
        Raises:
            ValueError: If input data does not have 80 features.
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block -------------------
        # Each qubit encodes its dedicated group of features with fixed rotations.
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RZ rotation: angle = (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])
                # Apply RY rotation: angle = π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])

        # ------------------- Intermediate Entanglement Layer (U_int) -------------------
        # Baseline ring connectivity: each qubit with its immediate neighbor
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
        
        # Hybrid additional connectivity:
        for qubit in range(self.n_qubits):
            if qubit % 2 == 0:  # even-indexed qubit
                partner = (qubit + 2) % self.n_qubits
            else:  # odd-indexed qubit
                partner = (qubit + 3) % self.n_qubits
            qml.CZ(wires=[qubit, partner])
        
        # ------------------- Second Encoding Block -------------------
        # Apply extra discrete phase shift based on qubit index, then reapply feature rotations
        for qubit in range(self.n_qubits):
            # Determine phase shift parameter for this qubit
            phase_shift = self.delta_even if (qubit % 2 == 0) else self.delta_odd
            qml.RZ(phi=phase_shift, wires=[qubit])
            
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RZ rotation: angle = (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])
                # Apply RY rotation: angle = π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])
        
        # ------------------- Final Entanglement Layer (U_final) -------------------
        # Reinforce nearest-neighbor correlations with ring connectivity
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])
