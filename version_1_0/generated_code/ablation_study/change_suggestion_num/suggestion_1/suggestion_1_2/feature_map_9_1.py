import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Standardized Modular Encoding with Hybrid Intermediate Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input evenly among 10 qubits (8 features per qubit).
    Each qubit undergoes two sequential mini-blocks of fixed rotations (RZ, RX, RZ, RX) with angles scaled by
    α₁·π and α₂·π, respectively. Between these two blocks, an intermediate hybrid entanglement layer is applied
    that first establishes local correlations via a nearest-neighbor CZ ring and then reinforces mid-range
    interactions by selectively applying CZ gates connecting qubits offset by five indices. Finally, a global
    entanglement layer (a complete graph of CZ gates) merges all qubit states.
    
    The overall circuit is defined as:
      |Φ(x)⟩ = U_global^(final) [ ⨂_{i=1}^{10} ∏_{j=5}^{8} R_fixed(α₂·π·x_{8(i-1)+j}) ]
                 U_hybrid^(intermediate) [ ⨂_{i=1}^{10} ∏_{j=1}^{4} R_fixed(α₁·π·x_{8(i-1)+j}) ] |0⟩^(⊗10),
    where U_hybrid^(intermediate) = U_local^(ring) · U_selective.
    """

    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0, selective_offset: int = 5) -> None:
        """Initialize the Standardized Modular Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            alpha1 (float, optional): Scaling factor for first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for second mini-block rotations. Default is 1.0.
            selective_offset (int, optional): Offset for selective long-range entanglement. Default is 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.selective_offset: int = selective_offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Standardized Modular Encoding with Hybrid Intermediate Entanglement.
        
        The input x is an 80-dimensional vector (8 features per qubit for 10 qubits) that is encoded as follows:
          1. First mini-block (rotations with α₁ scaling): For each qubit, apply a fixed sequence of rotations
             RZ, RX, RZ, RX using features indices 0-3 (per qubit) scaled by α₁·π.
          2. Intermediate hybrid entanglement layer:
             a. Local entanglement: Establish a nearest-neighbor CZ ring across qubits.
             b. Selective entanglement: Apply CZ gates between qubits that are offset by 'selective_offset' (e.g., 0 & 5, 1 & 6, ...).
          3. Second mini-block (rotations with α₂ scaling): For each qubit, apply the same fixed sequence of rotations
             RZ, RX, RZ, RX using features indices 4-7 (per qubit) scaled by α₂·π.
          4. Global entanglement layer: Apply CZ gates between all pairs of qubits, forming a complete graph.
        
        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,), e.g., (80,) for 10 qubits.
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, but got {x.shape[0]}")
        
        # First mini-block: Apply fixed rotation sequence (RZ, RX, RZ, RX) with angles = α₁·π·x
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            # First rotation: RZ using feature at index 0
            angle = self.alpha1 * np.pi * x[base_index + 0]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Second rotation: RX using feature at index 1
            angle = self.alpha1 * np.pi * x[base_index + 1]
            qml.RX(phi=angle, wires=[qubit])
            
            # Third rotation: RZ using feature at index 2
            angle = self.alpha1 * np.pi * x[base_index + 2]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Fourth rotation: RX using feature at index 3
            angle = self.alpha1 * np.pi * x[base_index + 3]
            qml.RX(phi=angle, wires=[qubit])
        
        # Intermediate Hybrid Entanglement Layer
        # a. Local entanglement: Nearest-neighbor CZ ring
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        # Close the ring by connecting the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # b. Selective long-range entanglement: Connect qubits offset by 'selective_offset'
        for i in range(self.n_qubits):
            target = i + self.selective_offset
            if target < self.n_qubits:
                qml.CZ(wires=[i, target])
        
        # Second mini-block: Apply fixed rotation sequence (RZ, RX, RZ, RX) with angles = α₂·π·x
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            # First rotation: RZ using feature at index 4
            angle = self.alpha2 * np.pi * x[base_index + 4]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Second rotation: RX using feature at index 5
            angle = self.alpha2 * np.pi * x[base_index + 5]
            qml.RX(phi=angle, wires=[qubit])
            
            # Third rotation: RZ using feature at index 6
            angle = self.alpha2 * np.pi * x[base_index + 6]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Fourth rotation: RX using feature at index 7
            angle = self.alpha2 * np.pi * x[base_index + 7]
            qml.RX(phi=angle, wires=[qubit])
        
        # Global entanglement layer: Apply a complete graph of CZ gates among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # End of the quantum feature map circuit construction
