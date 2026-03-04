import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OffsetTwoLayerUniformFeatureMap(BaseFeatureMap):
    """Offset Two‐Layer Uniform Feature Map with Tuned Scaling.

    This feature map splits the 80 PCA-reduced features into two equal groups (40 features each).
    In the first encoding layer, for a device with Q qubits, each qubit q is assigned features using a modulo rule:
      feature indices = q + 1 + r·Q  (with r = 0, …, n-1, where n = 40/Q).
    In 0-indexed Python code this becomes: feature index = q + r·Q.
    Each feature is embedded via a rotation gate with angle θ = 0.8π · x, following a fixed cyclic order of gates:
      Rz (if r mod 3 = 0), Rx (if r mod 3 = 1), Ry (if r mod 3 = 2).

    In the second layer, an offset O (set to Q/2 or floor(Q/2) for odd Q) is introduced so that qubit q receives features
      with indices = ((q + O) mod Q) + 1 + 40 + r·Q in mathematics, which translates to ((q + O) mod Q) + 40 + r·Q in 0-indexing.
    After each encoding layer, a ring of CNOT gates arranged in a closed loop (nearest-neighbor CNOTs) is applied to entangle the qubits.

    The overall unitary is given by:
      U(x) = U_ent^(2) · [⊗(q=0)^(Q-1) U_q^(2)(x)] · U_ent^(1) · [⊗(q=0)^(Q-1) U_q^(1)(x)],
    where U_ent^(l) = ∏_(q=0)^(Q-1) CNOT(q, (q+1) mod Q).
    """

    def __init__(self, n_qubits: int, total_features: int = 80) -> None:
        """Initialize the Offset Two‐Layer Uniform Feature Map with Tuned Scaling.

        Args:
            n_qubits (int): Number of qubits (Q). Although the design is agnostic to the number of qubits,
                            this implementation assumes that half of the features (i.e., 40) are evenly distributed.
            total_features (int, optional): Total number of features. Must be 80. Defaults to 80.

        Raises:
            ValueError: If total_features is not even or if half of total_features is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.total_features: int = total_features

        if total_features % 2 != 0:
            raise ValueError("Total features must be even.")

        half_features: int = total_features // 2
        if half_features % n_qubits != 0:
            raise ValueError("Half of the total features must be evenly divisible by the number of qubits.")

        # Number of rotations per qubit for each layer (n = 40 / Q)
        self.n_rotations_per_layer: int = half_features // n_qubits
        
        # Calculate offset O = floor(Q/2) (works for even and odd Q)
        self.offset: int = n_qubits // 2

        # Tuned scaling factor for rotation angles
        self.scaling: float = 0.8 * np.pi

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Offset Two‐Layer Uniform Feature Map with Tuned Scaling.

        The circuit consists of two encoding layers with intervening entanglement stages.
        Layer 1 encodes the first 40 features using rotations applied in a cyclic order (Rz, Rx, Ry).
        Layer 2 encodes the remaining 40 features after applying an offset to the qubit index.
        Each rotation uses an angle computed as θ = 0.8π · x[index].
        After each layer, a ring of CNOT gates is applied to create nearest-neighbor entanglement.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # --- Layer 1 Encoding ---
        # Use first half of features (indices 0 to 39 in 0-indexing).
        for qubit in range(self.n_qubits):
            for r in range(self.n_rotations_per_layer):
                # Compute feature index: mathematically q+1+r·Q becomes q + r·Q in 0-indexed arrays
                feature_index: int = qubit + r * self.n_qubits
                angle: float = self.scaling * x[feature_index]
                # Apply rotation in cyclic order: Rz if r mod 3 == 0, Rx if r mod 3 == 1, Ry if r mod 3 == 2
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # Apply entanglement after Layer 1: ring of CNOT gates
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])

        # --- Layer 2 Encoding ---
        # Use second half of features (indices 40 to 79 in 0-indexing).
        base_index: int = self.total_features // 2  # 40
        for qubit in range(self.n_qubits):
            # Apply offset O to shift the qubit assignment
            shifted_qubit: int = (qubit + self.offset) % self.n_qubits
            for r in range(self.n_rotations_per_layer):
                # Compute feature index: mathematically ((q+O) mod Q)+1+40+r·Q becomes ((q+O) mod Q)+40+r·Q in 0-indexing
                feature_index: int = base_index + shifted_qubit + r * self.n_qubits
                angle: float = self.scaling * x[feature_index]
                # Apply rotation in cyclic order
                if r % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif r % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])

        # Apply entanglement after Layer 2: ring of CNOT gates
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
