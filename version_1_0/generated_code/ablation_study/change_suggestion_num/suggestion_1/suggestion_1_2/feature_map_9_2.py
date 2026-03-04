import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Consistent Dual-Block Encoding with Sequential Hybrid Intermediate Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input evenly across 10 qubits (8 features per qubit).
    Each qubit is processed through two sequential mini-blocks. In the first mini-block, a fixed sequence of
    rotations (RZ, RX, RZ, RX) is applied with angles scaled by α₁·π. Immediately afterward, a sequential
    hybrid intermediate entanglement layer is activated: it first establishes local correlations via a
    nearest-neighbor CZ ring and then applies selective long-range CZ gates connecting qubits offset by five.
    In the second mini-block, the remaining four features are encoded by applying the same sequence of
    rotations scaled by α₂·π. Finally, a global entanglement layer, implemented as a complete graph of
    CZ gates, consolidates all qubit states.

    The overall circuit is given by:
      |Φ(x)⟩ = U_global^(final) [ ⨂_{i=1}^{10} ∏_{j=5}^{8} R_fixed(α₂π·x_{8(i-1)+j}) ]
                 U_hybrid^(sequential) [ ⨂_{i=1}^{10} ∏_{j=1}^{4} R_fixed(α₁π·x_{8(i-1)+j}) ] |0⟩^(⊗10),
    where U_hybrid^(sequential) = U_local^(ring) · U_selective.
    """

    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0, selective_offset: int = 5) -> None:
        """Initialize the feature map with the given hyperparameters.

        Args:
            n_qubits (int): Number of qubits to be used in the circuit (expected 10 for an 80-dimensional input).
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
            selective_offset (int, optional): Offset value for selective long-range CZ entanglement. Default is 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.selective_offset: int = selective_offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Consistent Dual-Block Encoding with Sequential Hybrid Intermediate Entanglement.
        
        The circuit encoding procedure is as follows:
          1. First mini-block: For each qubit, apply a fixed rotation sequence (RZ, RX, RZ, RX) with angles = α₁·π·x, using the first 4 features assigned to that qubit.
          2. Sequential Hybrid Intermediate Entanglement Layer:
             a. Local entanglement: Establish a nearest-neighbor CZ ring among qubits.
             b. Selective entanglement: Apply CZ gates between qubits separated by a fixed offset (e.g., offset of 5).
          3. Second mini-block: For each qubit, apply the same rotation sequence (RZ, RX, RZ, RX) with angles = α₂·π·x, using the remaining 4 features assigned to that qubit.
          4. Global entanglement layer: Apply CZ gates among all pairs of qubits, forming a complete graph.
        
        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,), e.g., (80,) for 10 qubits.
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, but got {x.shape[0]}")
        
        # First mini-block: Apply fixed rotation sequence (RZ, RX, RZ, RX) with angles = α₁·π·x
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            # RZ with feature index 0 scaled by α₁
            angle = self.alpha1 * np.pi * x[base_index + 0]
            qml.RZ(phi=angle, wires=[qubit])
            
            # RX with feature index 1 scaled by α₁
            angle = self.alpha1 * np.pi * x[base_index + 1]
            qml.RX(phi=angle, wires=[qubit])
            
            # RZ with feature index 2 scaled by α₁
            angle = self.alpha1 * np.pi * x[base_index + 2]
            qml.RZ(phi=angle, wires=[qubit])
            
            # RX with feature index 3 scaled by α₁
            angle = self.alpha1 * np.pi * x[base_index + 3]
            qml.RX(phi=angle, wires=[qubit])
        
        # Sequential Hybrid Intermediate Entanglement Layer
        # a. Local entanglement: Create a nearest-neighbor CZ ring
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        # Close the ring by connecting the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # b. Selective entanglement: Apply CZ gates between qubits offset by 'selective_offset'
        for i in range(self.n_qubits):
            target = i + self.selective_offset
            if target < self.n_qubits:
                qml.CZ(wires=[i, target])
        
        # Second mini-block: Apply fixed rotation sequence (RZ, RX, RZ, RX) with angles = α₂·π·x
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            # RZ with feature index 4 scaled by α₂
            angle = self.alpha2 * np.pi * x[base_index + 4]
            qml.RZ(phi=angle, wires=[qubit])
            
            # RX with feature index 5 scaled by α₂
            angle = self.alpha2 * np.pi * x[base_index + 5]
            qml.RX(phi=angle, wires=[qubit])
            
            # RZ with feature index 6 scaled by α₂
            angle = self.alpha2 * np.pi * x[base_index + 6]
            qml.RZ(phi=angle, wires=[qubit])
            
            # RX with feature index 7 scaled by α₂
            angle = self.alpha2 * np.pi * x[base_index + 7]
            qml.RX(phi=angle, wires=[qubit])
        
        # Global entanglement layer: Apply a complete graph of CZ gates among all pairs of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # End of the quantum feature map circuit construction
