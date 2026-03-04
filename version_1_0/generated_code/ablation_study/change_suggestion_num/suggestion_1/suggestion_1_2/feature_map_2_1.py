import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map implementing Block Encoding with Interleaved Global Entanglement.

    In this design, the 80-dimensional PCA-reduced input is partitioned so that each qubit is
    assigned a fixed number of features (default is 8 per qubit). These 8 features are divided into two
    sequential blocks of 4 rotations each. In the first block the qubit undergoes an alternating sequence
    of RZ and RX rotations with angles equal to π times the corresponding feature value. After these
    rotations, an interleaved entanglement layer is applied, first using a nearest-neighbor ring of CNOT
    gates (local entanglement) and then a complete graph of controlled-Z (CZ) gates (global entanglement).
    The process is repeated with the second block of rotations, followed by a final concluding global
    entanglement layer across all qubits.

    The overall circuit is given by:

      |Φ(x)⟩ = U_final [ ⨂_{i=1}^{n} ( E_i^(2) U_int E_i^(1) ) ] |0⟩^(⊗n) 

    where E_i^(1) and E_i^(2) are the first and second sets of rotations on qubit i, with U_int = U_local · U_global.
    
    Note: This implementation is independent of the number of qubits, though it will be executed on a 10-qubit simulator
    for the given 80-dimensional input vector (8 features per qubit).
    
    Args:
        BaseFeatureMap: Base class for feature maps.
    """

    def __init__(self, n_qubits: int, features_per_qubit: int = 8, rotation_multiplier: float = np.pi) -> None:
        """Initialize the SeedFeatureMap.

        Args:
            n_qubits (int): Number of qubits.
            features_per_qubit (int, optional): Number of features per qubit. Default is 8.
            rotation_multiplier (float, optional): Multiplier for rotation angles (typically π). Default is np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.features_per_qubit: int = features_per_qubit
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Block Encoding with Interleaved Global Entanglement feature map.
        The 80-dimensional input is partitioned per qubit and encoded via sequential rotation and entanglement layers.

        Args:
            x (np.ndarray): Input data with shape (n_qubits * features_per_qubit,), e.g. (80,) for 10 qubits and 8 features each.
        """
        # Check that the input dimensions match the expected size
        expected_length = self.n_qubits * self.features_per_qubit
        if x.shape[0] != expected_length:
            raise ValueError(f"Input dimension mismatch, expected {expected_length} features.")

        m = self.features_per_qubit  # Total features per qubit (default m=8)
        half_block = m // 2         # 4 rotations per block

        # First block of rotations: For each qubit, use the first half_block features.
        # Alternating between RZ and RX rotations (RZ for even-indexed rotations, RX for odd-indexed).
        for qubit in range(self.n_qubits):
            for j in range(half_block):
                feature_value = x[qubit * m + j]
                rotation_angle = self.rotation_multiplier * feature_value
                if j % 2 == 0:
                    qml.RZ(phi=rotation_angle, wires=[qubit])
                else:
                    qml.RX(phi=rotation_angle, wires=[qubit])

        # Interleaved Hybrid Entanglement Layer (U_int):
        # 1. Local entanglement: Nearest-neighbor ring using CNOT gates.
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits  # Wrap around to form a ring
            qml.CNOT(wires=[qubit, next_qubit])

        # 2. Global entanglement: Complete graph using controlled-Z (CZ) gates.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Second block of rotations: For each qubit, process the remaining half_block features.
        for qubit in range(self.n_qubits):
            for j in range(half_block, m):
                feature_value = x[qubit * m + j]
                rotation_angle = self.rotation_multiplier * feature_value
                # Use the same alternating pattern: even index within block -> RZ, odd index -> RX
                if ((j - half_block) % 2) == 0:
                    qml.RZ(phi=rotation_angle, wires=[qubit])
                else:
                    qml.RX(phi=rotation_angle, wires=[qubit])

        # Final Global Entanglement Layer (U_final): Complete graph using CZ gates to tie together all qubits.
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
