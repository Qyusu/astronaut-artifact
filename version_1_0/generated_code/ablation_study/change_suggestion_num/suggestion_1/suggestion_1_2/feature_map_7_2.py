import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Direct Dual-Scale Modular Encoding with Unified Entanglement Feature Map.

    In this design for a 10-qubit system (80 input features), the input is evenly distributed so that each qubit
    encodes 8 features. These 8 features are organized into two sequential mini-blocks of 4 rotations each. The
    first mini-block uses rotations scaled by the factor α₁ and the second mini-block employs rotations scaled by
    α₂. No intermediate entanglement layer is applied between the mini-blocks, thereby preserving global correlations.
    Finally, a unified entanglement layer is applied, constructed as the product of a nearest-neighbor CZ ring
    (local entanglement) and a complete graph of CZ gates (global entanglement). This approach fuses local and
    global interactions to capture both detailed and holistic feature representations.

    The overall encoding follows the formula:
        |Φ(x)⟩ = U_unified [ ⨂_{i=1}^{10} ( ∏_{j=1}^{4} R_{axis(j)}(α₁π · x_{8(i-1)+j}) · ∏_{j=5}^{8} R_{axis(j)}(α₂π · x_{8(i-1)+j}) ) ] |0⟩^(⊗10),
    where U_unified = U_local^(ring) · U_global^(complete).
    """

    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0) -> None:
        """Initialize the Direct Dual-Scale Modular Encoding with Unified Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (for a 10-qubit simulator, the input must have 80 features).
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for Direct Dual-Scale Modular Encoding with Unified Entanglement.
        
        The input x is an 80-dimensional vector (for 10 qubits), where for each qubit i the 8 features are split into:
          - First mini-block (features indices 0-3): rotations with angles = α₁ * π * x, applied in an alternating
            sequence (RZ, RX, RZ, RX).
          - Second mini-block (features indices 4-7): rotations with angles = α₂ * π * x, using the same alternating
            pattern.
        After encoding the data through these two mini-blocks, a unified entanglement layer is applied. This layer
        is realized by combining a nearest-neighbor CZ ring with a complete graph of CZ gates, thereby fusing local
        and global entanglement effects.
        
        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,), e.g., (80,) for a 10-qubit system.
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, but got {x.shape[0]}")

        # For each qubit, sequentially apply two mini-blocks of rotations without an intermediate entangling layer.
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            
            # First mini-block: encode features 0-3 using scaling factor α₁
            for mini_index in range(4):
                angle = self.alpha1 * np.pi * x[base_index + mini_index]
                # Use alternating rotation gates: even indices -> RZ, odd indices -> RX
                if mini_index % 2 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])
            
            # Second mini-block: encode features 4-7 using scaling factor α₂
            for mini_index in range(4):
                angle = self.alpha2 * np.pi * x[base_index + 4 + mini_index]
                if mini_index % 2 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])

        # Unified entanglement layer: combine a nearest-neighbor CZ ring with a complete graph of CZ gates
        
        # Nearest-neighbor CZ ring (local entanglement): connect each qubit to its neighbor, with periodic boundary
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
        # Close the ring by connecting the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # Complete graph entanglement (global entanglement): apply CZ between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # End of feature map construction
