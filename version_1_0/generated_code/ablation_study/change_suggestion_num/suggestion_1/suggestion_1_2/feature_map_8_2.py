import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Modular Encoding with Dual-Phase Intermediate Entanglement Feature Map.

    In this approach, an 80-dimensional input (for a 10-qubit system) is partitioned so that each qubit encodes 8 features.
    The encoding process is organized in two mini-blocks separated by a hybrid intermediate entanglement layer.

    First mini-block:
      - For each qubit, apply rotations in an alternating sequence of RZ and RX with angles computed as α₁·π·x using the first 4 features.

    Hybrid Intermediate Entanglement Layer (U_hybrid):
      a. Local entanglement: A nearest-neighbor CZ ring enhanced with echo pulses to mitigate error propagation (captures short-range correlations).
      b. Selective entanglement: CZ gates are applied between qubits separated by a fixed offset (e.g. qubit 0 with qubit 5, 1 with 6, etc.) to capture mid-range correlations.

    Second mini-block:
      - For each qubit, apply a complementary sequence of rotations (RX followed by RZ, repeated) with angles computed as α₂·π·x using the remaining 4 features.

    Finally, a global entanglement layer is applied via a complete graph of CZ gates across all qubits, ensuring full integration of the encoded information.

    The overall circuit can be expressed as:
      |Φ(x)⟩ = U_global [ ⨂_{i=1}^{10} ( ∏_{j=5}^{8} R_{axis(j)}(α₂π x_{8(i-1)+j}) ) ] · U_hybrid 
                 [ ⨂_{i=1}^{10} ( ∏_{j=1}^{4} R_{axis(j)}(α₁π x_{8(i-1)+j}) ) ] |0⟩^{⊗10},
    where U_hybrid = U_local^(ring) · U_selective.
    """

    def __init__(self, n_qubits: int, alpha1: float = 1.0, alpha2: float = 1.0, selective_offset: int = 5) -> None:
        """Initialize the Hybrid Modular Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input).
            alpha1 (float, optional): Scaling factor for the first mini-block rotations. Default is 1.0.
            alpha2 (float, optional): Scaling factor for the second mini-block rotations. Default is 1.0.
            selective_offset (int, optional): Fixed offset for pairing qubits in selective long-range entanglement. Default is 5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha1: float = alpha1
        self.alpha2: float = alpha2
        self.selective_offset: int = selective_offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hybrid Modular Encoding with Dual-Phase Intermediate Entanglement.
        
        The input x is an 80-dimensional vector (for 10 qubits, 8 features per qubit) processed in the following steps:
          1. First mini-block: For each qubit, apply rotations (RZ, RX, RZ, RX) using features indices 0-3 scaled by α₁·π.
          2. Hybrid intermediate entanglement layer:
             a. Local entanglement: Form a nearest-neighbor CZ ring with echo pulses to capture short-range correlations.
             b. Selective long-range entanglement: Apply CZ gates between qubits separated by a fixed offset (e.g., 0 with 5, 1 with 6, etc.) to capture mid-range correlations.
          3. Second mini-block: For each qubit, apply complementary rotations (RX, RZ, RX, RZ) using features indices 4-7 scaled by α₂·π.
          4. Global entanglement layer: Connect all qubits with CZ gates forming a complete graph.
        
        Args:
            x (np.ndarray): Input feature vector of shape (8 * n_qubits,), e.g., (80,) for a 10-qubit system.
        """
        expected_features = 8 * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Expected input feature vector of length {expected_features}, but got {x.shape[0]}")
        
        # First mini-block: Apply rotations (RZ, RX, RZ, RX) based on the first 4 features per qubit
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            # Rotation 1: RZ with angle = α₁·π·x
            phi = self.alpha1 * np.pi * x[base_index + 0]
            qml.RZ(phi=phi, wires=qubit)
            # Rotation 2: RX with angle = α₁·π·x
            phi = self.alpha1 * np.pi * x[base_index + 1]
            qml.RX(phi=phi, wires=qubit)
            # Rotation 3: RZ with angle = α₁·π·x
            phi = self.alpha1 * np.pi * x[base_index + 2]
            qml.RZ(phi=phi, wires=qubit)
            # Rotation 4: RX with angle = α₁·π·x
            phi = self.alpha1 * np.pi * x[base_index + 3]
            qml.RX(phi=phi, wires=qubit)
        
        # Hybrid Intermediate Entanglement Layer
        # a. Local entanglement: Nearest-neighbor CZ ring with echo pulses
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])
            # Echo pulses to mitigate errors
            qml.PauliX(wires=i)
            qml.PauliX(wires=i + 1)
            qml.CZ(wires=[i, i + 1])
            qml.PauliX(wires=i)
            qml.PauliX(wires=i + 1)
        # Close the ring by connecting the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
        qml.PauliX(wires=self.n_qubits - 1)
        qml.PauliX(wires=0)
        qml.CZ(wires=[self.n_qubits - 1, 0])
        qml.PauliX(wires=self.n_qubits - 1)
        qml.PauliX(wires=0)
        
        # b. Selective long-range entanglement: Apply CZ gates between qubits with a fixed offset
        for i in range(self.n_qubits // 2):
            paired_qubit = i + self.selective_offset
            if paired_qubit < self.n_qubits:
                qml.CZ(wires=[i, paired_qubit])
        
        # Second mini-block: Apply complementary rotations (RX, RZ, RX, RZ) based on the last 4 features per qubit
        for qubit in range(self.n_qubits):
            base_index = 8 * qubit
            # Rotation 1: RX with angle = α₂·π·x
            phi = self.alpha2 * np.pi * x[base_index + 4]
            qml.RX(phi=phi, wires=qubit)
            # Rotation 2: RZ with angle = α₂·π·x
            phi = self.alpha2 * np.pi * x[base_index + 5]
            qml.RZ(phi=phi, wires=qubit)
            # Rotation 3: RX with angle = α₂·π·x
            phi = self.alpha2 * np.pi * x[base_index + 6]
            qml.RX(phi=phi, wires=qubit)
            # Rotation 4: RZ with angle = α₂·π·x
            phi = self.alpha2 * np.pi * x[base_index + 7]
            qml.RZ(phi=phi, wires=qubit)
        
        # Global entanglement layer: Apply a complete graph of CZ gates among all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # End of the feature map circuit construction