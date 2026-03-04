import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Selective Cyclic Chain Reuploading Feature Map.

    This feature map partitions an 80-dimensional input vector into eight sequential blocks, with each block
    (assumed to be normalized) being encoded on a 10-qubit system via RY rotations scaled by π·x. After each
    encoding layer, chain entanglement is applied through CNOT gates connecting adjacent qubits (from qubit 0
    to qubit 9 in 0-indexed notation). In addition, at the fourth layer an extra CNOT gate is inserted to
    connect the last qubit (qubit 9) back to the first qubit (qubit 0), thereby enhancing long-range correlations.
    Finally, a non-trainable phase-correction is applied on every qubit post-entanglement to help mitigate
    decoherence effects in deeper circuits.

    The overall circuit implements the following transformation:

      |Φ(x)⟩ = ∏_(j=1)^8 [ U_chain^(j) · ∏_(k=1)^10 RY(π · x_[10(j-1)+k]) ] |0⟩^(⊗10)

    where for layer j (with 1-indexed notation):
      - For j ≠ 4: U_chain^(j) = ∏_(i=1)^9 CNOT(i, i+1)
      - For j = 4: U_chain^(4) = (∏_(i=1)^9 CNOT(i, i+1)) · CNOT(10, 1)

    Note: In the code below, qubit indices are 0-indexed; thus, the chain is implemented from qubit 0 to 9 and the extra
    cyclic entanglement in the fourth layer is implemented as a CNOT from qubit 9 to 0.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, phi_corr: float = 0.1) -> None:
        """Initialize the Selective Cyclic Chain Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input split into 8 blocks, this should be 10.
            n_layers (int, optional): Number of encoding layers. Default is 8.
            phi_corr (float, optional): Fixed non-trainable phase correction angle applied after entanglement. Default is 0.1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.phi_corr: float = phi_corr

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Selective Cyclic Chain Reuploading Feature Map.

        The input x should be a 1D NumPy array with length equal to n_qubits * n_layers (e.g., 80 for a 10-qubit system
        with 8 layers). In each layer, the following operations are applied:
          1. Each feature in the block is encoded using an RY rotation with angle = π * x_feature.
          2. A forward chain entanglement is applied via CNOT gates connecting adjacent qubits (qubit 0 → 1, 1 → 2, ..., 8 → 9).
          3. For the fourth layer (layer index 3 in 0-indexing), an extra CNOT is inserted (from qubit 9 to 0) to enable
             cyclic connectivity.
          4. A fixed phase correction is applied to every qubit using a PhaseShift gate with angle phi_corr.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_features: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector length {x.shape[0]} does not match expected {expected_features}.")

        # Loop over each encoding layer
        for layer in range(self.n_layers):
            offset: int = layer * self.n_qubits

            # Encode block features using RY rotations
            for qubit in range(self.n_qubits):
                feature_index: int = offset + qubit
                angle: float = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Apply chain entanglement: forward chain connecting qubit 0 -> 1, 1 -> 2, ..., 8 -> 9
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # For the fourth layer (layer index 3), add an extra CNOT from qubit 9 back to qubit 0
            if layer == 3:
                qml.CNOT(wires=[self.n_qubits - 1, 0])

            # Apply non-trainable phase correction to every qubit to help mitigate decoherence
            for qubit in range(self.n_qubits):
                qml.PhaseShift(phi=self.phi_corr, wires=[qubit])
