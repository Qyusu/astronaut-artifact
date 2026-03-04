import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TwoLayerOffsetFeatureMap(BaseFeatureMap):
    """Two-Layer Offset Feature Map with Standard π Scaling.

    In this feature map, the 80 PCA-reduced features are partitioned into two equal groups.
    For a device with Q qubits (e.g., Q = 10), the first layer encodes the first 40 features using a simple modulo rule.
    Each qubit q receives features with indices (q+1, q+1+Q, q+1+2Q, ...), which in 0-indexed form become (q, q+Q, q+2Q, ...).
    These features are encoded via a fixed cyclic sequence of rotation gates: RZ, RX, and RY, with rotation angles computed as
    θ = π · x, where x is the input feature.

    In the second layer, an offset O = Q/2 is added to the modulo index to reassign the remaining 40 features in a shifted pattern.
    A ring entanglement layer using nearest-neighbor CNOT gates arranged in a closed loop is applied after each layer, 
    thereby enhancing cross-qubit interactions and feature diversity.

    The overall unitary is given by:
      U(x) = U_ent^(2)[ ⊗_{q=0}^{Q-1} U_q^(2)(x) ] U_ent^(1)[ ⊗_{q=0}^{Q-1} U_q^(1)(x) ],
    where U_q^(1)(x) and U_q^(2)(x) represent the per-qubit rotations in layers 1 and 2 respectively,
    and U_ent^(1) and U_ent^(2) are the ring entanglement layers implemented via CNOT gates.
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Two-Layer Offset Feature Map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            total_features (int, optional): Total number of features. Defaults to 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        # Ensure the total_features is even for partitioning into two equal groups
        if total_features % 2 != 0:
            raise ValueError("Total features must be even.")

        half_features: int = total_features // 2  # 40 features per layer
        if half_features % n_qubits != 0:
            raise ValueError("Half of the total features must be evenly divisible by the number of qubits.")

        # Number of rotations per qubit per layer
        self.n_group_rotations: int = half_features // n_qubits  # For 10 qubits, this is 4 rotations per qubit

        # Offset for the second layer (O = Q/2 for even Q, floor(Q/2) for odd Q)
        self.offset: int = n_qubits // 2

        # Scaling factor for rotation angles (standard π scaling)
        self.scaling: float = np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Two-Layer Offset Feature Map with Standard π Scaling.

        This method encodes the input data into two sequential layers:
          - Layer 1: Encodes the first 40 features using a simple modulo assignment.
          - Layer 2: Encodes the remaining 40 features with an offset to enhance cross-qubit interaction.
        After each layer, a ring of CNOT gates is applied to entangle the qubits.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # --- Layer 1: Encode first 40 features ---
        for qubit in range(self.n_qubits):
            for r in range(self.n_group_rotations):
                # Compute the feature index for layer 1: corresponds to (q+1+r·Q) in 1-indexing, or (q + r*Q) in 0-indexing
                feature_index: int = qubit + r * self.n_qubits
                angle: float = self.scaling * x[feature_index]

                # Apply rotation in cyclic order: RZ if r mod 3 == 0, RX if r mod 3 == 1, RY if r mod 3 == 2
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # --- Entanglement after Layer 1 ---
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # --- Layer 2: Encode remaining 40 features with offset ---
        base_index: int = self.total_features // 2  # Starting index for second group (40)
        for qubit in range(self.n_qubits):
            # Determine the shifted qubit index for feature assignment using the offset
            shifted_qubit: int = (qubit + self.offset) % self.n_qubits
            for r in range(self.n_group_rotations):
                # Compute the feature index for layer 2: ((q+O) mod Q)+1+40+r·Q in 1-indexing becomes shifted_qubit + 40 + r*n_qubits in 0-indexing
                feature_index: int = base_index + shifted_qubit + r * self.n_qubits
                angle: float = self.scaling * x[feature_index]

                # Apply rotation in cyclic order
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # --- Entanglement after Layer 2 ---
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
