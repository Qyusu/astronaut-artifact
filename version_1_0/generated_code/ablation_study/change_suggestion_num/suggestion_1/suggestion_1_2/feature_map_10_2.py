import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Complementary Pauli Sequence Encoding with Alternating Mini-block Rotation Patterns Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input evenly across 10 qubits (8 features per qubit).
    Each qubit processes its 8 features in two sequential mini-blocks of 4 rotations each:

      1. First mini-block (R^(1) rotations):
         Applies a fixed rotation sequence: RZ -> RX -> RZ -> RX with rotation angles computed as:
         angle = α₁ * π * x, using features indices 0,1,2,3 for each qubit.

      2. Intermediate Hybrid Entanglement Layer (U_hybrid):
         Combines a local entanglement layer (a nearest-neighbor CZ ring with wrap-around) with
         selective long-range CZ connections between qubits offset by a given selective_offset (default 5).
         This layer aims to capture both local and mid-range feature correlations.

      3. Second mini-block (R^(2) rotations):
         Applies an alternate rotation sequence to provide complementary phase encoding.
         The sequence used is: RZ -> RY -> RX -> RY with rotation angles computed as:
         angle = α₂ * π * x, using features indices 4,5,6,7 for each qubit.

      4. Global Entanglement Layer (U_global):
         Implements a complete entanglement graph where CZ gates are applied among all pairs of qubits, unifying
         their states into a high-dimensional representation.

    The full circuit is expressed as:

      |Φ(x)⟩ = U_global [ ⨂ (i=1)^10 ∏ (j=1)^4 R^(2)_{axis(j)}(α₂ π·x_{8(i-1)+4+j}) ]
                U_hybrid [ ⨂ (i=1)^10 ∏ (j=1)^4 R^(1)_{axis(j)}(α₁ π·x_{8(i-1)+j}) ] |0⟩^(⊗10)

    Hyperparameters:
      - alpha1: Scaling factor for the first mini-block rotations (default 1.0).
      - alpha2: Scaling factor for the second mini-block rotations (default 1.0).
      - selective_offset: The qubit offset used in the selective long-range entanglement layer (default 5).
    
    Note: The input x is expected to be an 80-dimensional NumPy array (or 8 * n_qubits-dimensional in general).
    """
    
    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0, selective_offset: int = 5) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, this should be 10.
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
            selective_offset (int, optional): Offset for selective long-range entanglement. Default is 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.selective_offset: int = selective_offset
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Complementary Pauli Sequence Encoding with Alternating Mini-block Rotation Patterns.

        The circuit is constructed in the following steps:
          1. First mini-block:
             For each qubit, apply the rotation sequence:
               RZ -> RX -> RZ -> RX with rotation angles = alpha1 * π * x (using the first 4 features per qubit).
          2. Intermediate Hybrid Entanglement Layer:
             a. Local entanglement via a nearest-neighbor CZ ring (with wrap-around).
             b. Selective long-range entanglement via CZ gates between qubits offset by 'selective_offset'.
          3. Second mini-block:
             For each qubit, apply the rotation sequence:
               RZ -> RY -> RX -> RY with rotation angles = alpha2 * π * x (using the remaining 4 features per qubit).
          4. Global Entanglement Layer:
             Apply CZ gates among all pairs of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,), e.g. (80,) for 10 qubits.
        """
        expected_features: int = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, but got {x.shape[0]}")
        
        # 1. First Mini-block: Fixed rotation sequence (RZ, RX, RZ, RX) using features 0-3 per qubit
        for qubit in range(self.n_qubits):
            base_index: int = 8 * qubit
            # Rotation 1: RZ with feature index 0
            angle: float = self.alpha1 * np.pi * x[base_index + 0]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Rotation 2: RX with feature index 1
            angle = self.alpha1 * np.pi * x[base_index + 1]
            qml.RX(phi=angle, wires=[qubit])
            
            # Rotation 3: RZ with feature index 2
            angle = self.alpha1 * np.pi * x[base_index + 2]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Rotation 4: RX with feature index 3
            angle = self.alpha1 * np.pi * x[base_index + 3]
            qml.RX(phi=angle, wires=[qubit])
        
        # 2. Intermediate Hybrid Entanglement Layer
        # a. Local entanglement: Create a nearest-neighbor CZ ring (including wrap-around)
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # b. Selective long-range entanglement: Apply CZ gates between qubits with an offset of 'selective_offset'
        for i in range(self.n_qubits):
            target: int = i + self.selective_offset
            if target < self.n_qubits:
                qml.CZ(wires=[i, target])
        
        # 3. Second Mini-block: Alternate rotation sequence (RZ, RY, RX, RY) using features 4-7 per qubit
        for qubit in range(self.n_qubits):
            base_index: int = 8 * qubit
            # Rotation 1: RZ with feature index 4
            angle: float = self.alpha2 * np.pi * x[base_index + 4]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Rotation 2: RY with feature index 5
            angle = self.alpha2 * np.pi * x[base_index + 5]
            qml.RY(phi=angle, wires=[qubit])
            
            # Rotation 3: RX with feature index 6
            angle = self.alpha2 * np.pi * x[base_index + 6]
            qml.RX(phi=angle, wires=[qubit])
            
            # Rotation 4: RY with feature index 7
            angle = self.alpha2 * np.pi * x[base_index + 7]
            qml.RY(phi=angle, wires=[qubit])
        
        # 4. Global Entanglement Layer: Apply a complete graph of CZ gates among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # End of feature map circuit construction
