import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Optimized Modular Encoding with Intermediate Local Entanglement Feature Map.

    In this design, an 80-dimensional input (for a 10-qubit system) is evenly partitioned so that each qubit encodes 8 features.
    Each qubit processes its assigned features in two sequential mini-blocks separated by an intermediate entanglement layer.
      1. The first mini-block applies fixed rotations (alternating RZ and RX) with angles computed as α₁·π·x.
      2. An intermediate entanglement layer is applied using a nearest-neighbor CZ ring enhanced with echo techniques
         to help mitigate error propagation.
      3. The second mini-block applies complementary rotations (alternating RX and RZ) with angles computed as α₂·π·x.
      4. Finally, a global entanglement layer is applied by implementing a complete graph of CZ gates across all qubits.

    The overall encoding is given by:
      |Φ(x)⟩ = U_global [ ⨂_{i=1}^{10} ( ∏_{j=5}^{8} R_axis(α₂ π x_{8(i-1)+j}) ) ]
              · U_local^(ring) [ ⨂_{i=1}^{10} ( ∏_{j=1}^{4} R_axis(α₁ π x_{8(i-1)+j}) ) ] |0⟩^(⊗10),
    where U_local^(ring) is the nearest-neighbor CZ ring with echo and U_global is the complete graph entanglement.
    """

    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0) -> None:
        """Initialize the Optimized Modular Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for Optimized Modular Encoding with Intermediate Local Entanglement.

        The input x is an 80-dimensional vector (for 10 qubits, 8 features per qubit) and is processed as follows:
          1. For each qubit, apply the first mini-block (features indices 0-3) using fixed rotations in an alternating pattern:
             RZ, RX, RZ, RX with angles = α₁ * π * x.
          2. Apply an intermediate local entanglement layer using a nearest-neighbor CZ ring enhanced via echo techniques.
          3. For each qubit, apply the second mini-block (features indices 4-7) using complementary rotations in the order:
             RX, RZ, RX, RZ with angles = α₂ * π * x.
          4. Finally, apply a global entanglement layer as a complete graph of CZ gates across all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,), e.g., (80,) for a 10-qubit system.
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, but got {x.shape[0]}")

        # First mini-block: Fixed rotations for each qubit using features indices 0-3 with scaling factor α₁
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            # Rotation ordering: RZ, RX, RZ, RX
            angle = self.alpha1 * np.pi * x[base_index + 0]
            qml.RZ(phi=angle, wires=qubit)
            angle = self.alpha1 * np.pi * x[base_index + 1]
            qml.RX(phi=angle, wires=qubit)
            angle = self.alpha1 * np.pi * x[base_index + 2]
            qml.RZ(phi=angle, wires=qubit)
            angle = self.alpha1 * np.pi * x[base_index + 3]
            qml.RX(phi=angle, wires=qubit)

        # Intermediate local entanglement layer: Nearest-neighbor CZ ring enhanced with echo techniques
        # For each adjacent pair of qubits, apply an echo sequence to mitigate error propagation
        for i in range(self.n_qubits - 1):
            # First CZ operation
            qml.CZ(wires=[i, i + 1])
            # Echo pulses: apply X gates on both qubits
            qml.PauliX(wires=i)
            qml.PauliX(wires=i + 1)
            # Second CZ operation
            qml.CZ(wires=[i, i + 1])
            # Revert echo pulses
            qml.PauliX(wires=i)
            qml.PauliX(wires=i + 1)

        # Close the ring by handling the edge case between the last qubit and the first qubit
        qml.CZ(wires=[self.n_qubits - 1, 0])
        qml.PauliX(wires=self.n_qubits - 1)
        qml.PauliX(wires=0)
        qml.CZ(wires=[self.n_qubits - 1, 0])
        qml.PauliX(wires=self.n_qubits - 1)
        qml.PauliX(wires=0)

        # Second mini-block: Complementary rotations for each qubit using features indices 4-7 with scaling factor α₂
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            # Complementary rotation ordering: RX, RZ, RX, RZ
            angle = self.alpha2 * np.pi * x[base_index + 4]
            qml.RX(phi=angle, wires=qubit)
            angle = self.alpha2 * np.pi * x[base_index + 5]
            qml.RZ(phi=angle, wires=qubit)
            angle = self.alpha2 * np.pi * x[base_index + 6]
            qml.RX(phi=angle, wires=qubit)
            angle = self.alpha2 * np.pi * x[base_index + 7]
            qml.RZ(phi=angle, wires=qubit)

        # Global entanglement layer: Complete graph of CZ gates among all pairs of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # End of feature map circuit construction