import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Alternating Rotation Sequence Modular Encoding with Hybrid Intermediate Entanglement Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input evenly across 10 qubits (8 features per qubit).
    For each qubit, the encoding is divided into two sequential mini-blocks of four rotations each.

    In the first mini-block, a standardized rotation sequence is applied in the order:
        RZ, RX, RZ, RX
    with rotation angles computed as α₁ · π · x (using the first 4 features per qubit).

    A hybrid intermediate entanglement layer follows, which consists of:
      (a) a local entanglement layer forming a nearest-neighbor CZ ring,
      (b) a selective long-range CZ entanglement connecting qubits offset by a fixed value (default offset 5).

    Additionally, an error mitigation stage inspired by randomized measurement schemes is inserted next.
    This stage applies for each qubit a pair of RZ rotations (a randomized phase followed by its inverse) to
    emulate error-robustness without altering the overall state.

    In the second mini-block, an alternate rotation order is used to inject complementary phase information:
        RX, RZ, RX, RZ
    with rotation angles determined as α₂ · π · x (using the remaining 4 features per qubit).

    Finally, a global entanglement layer is applied as a complete CZ graph connecting all qubit pairs,
    consolidating local and global correlations within the quantum state.

    The overall circuit is given by:

      |Φ(x)⟩ = U_global [ ⨂(i=1)^(10) ∏_(j=1)^(4) R^(2)_{{axis(j)}} (α₂π · x_(8(i-1)+4+j)) ]
                U_hybrid [ ⨂(i=1)^(10) ∏_(j=1)^(4) R^(1)_{{axis(j)}} (α₁π · x_(8(i-1)+j)) ] |0⟩^(⊗10),

    where U_hybrid = U_local^(ring) · U_selective. 
    (A dynamic recalibration mechanism may update the scaling factors α₁ and α₂ according to new PCA statistics,
    and the error mitigation strategy is applied via randomized-phase insertions.)
    
    Note: The input x must be an 80-dimensional NumPy array (or 8*n_qubits-dimensional array in general).
    
    Hyperparameters:
      - alpha1: Scaling factor for the first mini-block rotations (default 1.0).
      - alpha2: Scaling factor for the second mini-block rotations (default 1.0).
      - selective_offset: Offset for selective long-range CZ entanglement (default 5).
      - mitigation: Boolean flag to activate the error mitigation layer (default True).
      - seed: Optional random seed for fixing the randomized mitigation angles.
    """

    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0, selective_offset: int = 5, mitigation: bool = True, seed: int = None) -> None:
        """Initialize the feature map with the given hyperparameters.

        Args:
            n_qubits (int): Number of qubits (should match the partitioning of the input, e.g. 10 for 80 features).
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
            selective_offset (int, optional): Qubit offset for selective long-range entanglement. Default is 5.
            mitigation (bool, optional): If True, applies an error mitigation layer using randomized phase rotations. Default is True.
            seed (int, optional): Random seed for generating mitigation angles. Default is None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.selective_offset: int = selective_offset
        self.mitigation: bool = mitigation

        if self.mitigation:
            if seed is not None:
                np.random.seed(seed)
            # Generate a fixed random angle for each qubit to be used in the error mitigation layer
            self.mitigation_angles: np.ndarray = np.random.uniform(0, 2 * np.pi, size=self.n_qubits)
        else:
            self.mitigation_angles: np.ndarray = np.zeros(self.n_qubits)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Rotation Sequence Modular Encoding with Hybrid Intermediate Entanglement.

        The procedure is as follows:
          1. First mini-block: For each qubit, apply a fixed rotation sequence (RZ, RX, RZ, RX) with angles = α₁·π·x using the first 4 features.
          2. Hybrid intermediate entanglement layer:
             a. Local entanglement: Nearest-neighbor CZ ring connecting consecutive qubits (with wrap-around).
             b. Selective long-range entanglement: Apply CZ gates between qubits offset by 'selective_offset'.
          3. Error mitigation layer: For each qubit, apply a randomized RZ rotation followed by its inverse, emulating a randomized measurement scheme.
          4. Second mini-block: For each qubit, apply an alternate rotation sequence (RX, RZ, RX, RZ) with angles = α₂·π·x using the remaining 4 features.
          5. Global entanglement layer: Apply CZ gates among all pairs of qubits, forming a complete graph.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,), e.g., (80,) for 10 qubits.
        """
        expected_features: int = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, but got {x.shape[0]}")
        
        # First mini-block: Standard rotation sequence (RZ, RX, RZ, RX) with angles = alpha1 * π * x
        for qubit in range(self.n_qubits):
            base_index: int = 8 * qubit
            # Rotation 1: RZ
            angle: float = self.alpha1 * np.pi * x[base_index + 0]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Rotation 2: RX
            angle = self.alpha1 * np.pi * x[base_index + 1]
            qml.RX(phi=angle, wires=[qubit])
            
            # Rotation 3: RZ
            angle = self.alpha1 * np.pi * x[base_index + 2]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Rotation 4: RX
            angle = self.alpha1 * np.pi * x[base_index + 3]
            qml.RX(phi=angle, wires=[qubit])
        
        # Hybrid Intermediate Entanglement Layer
        # a. Local entanglement: Nearest-neighbor CZ ring (with wrap-around)
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # b. Selective long-range entanglement: CZ gates between qubits offset by 'selective_offset'
        for i in range(self.n_qubits):
            target: int = i + self.selective_offset
            if target < self.n_qubits:
                qml.CZ(wires=[i, target])
        
        # Error Mitigation Layer: Apply a pair of RZ rotations (random phase and its inverse) for each qubit
        if self.mitigation:
            for qubit in range(self.n_qubits):
                mitigation_angle: float = self.mitigation_angles[qubit]
                qml.RZ(phi=mitigation_angle, wires=[qubit])
                qml.RZ(phi=-mitigation_angle, wires=[qubit])
        
        # Second mini-block: Alternate rotation sequence (RX, RZ, RX, RZ) with angles = alpha2 * π * x
        for qubit in range(self.n_qubits):
            base_index: int = 8 * qubit
            # Rotation 1: RX with feature index 4
            angle: float = self.alpha2 * np.pi * x[base_index + 4]
            qml.RX(phi=angle, wires=[qubit])
            
            # Rotation 2: RZ with feature index 5
            angle = self.alpha2 * np.pi * x[base_index + 5]
            qml.RZ(phi=angle, wires=[qubit])
            
            # Rotation 3: RX with feature index 6
            angle = self.alpha2 * np.pi * x[base_index + 6]
            qml.RX(phi=angle, wires=[qubit])
            
            # Rotation 4: RZ with feature index 7
            angle = self.alpha2 * np.pi * x[base_index + 7]
            qml.RZ(phi=angle, wires=[qubit])
        
        # Global Entanglement Layer: Apply a complete graph of CZ gates among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # End of feature map circuit construction
