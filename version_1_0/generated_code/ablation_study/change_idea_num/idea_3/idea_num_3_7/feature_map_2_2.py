import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicOverlapFeatureMap(BaseFeatureMap):
    """Cyclic Overlap Feature Map.

    This feature map encodes an 80-dimensional input vector into an 8-layer quantum circuit on a 10-qubit system.
    For each layer l (1 ≤ l ≤ 8) and qubit i (1 ≤ i ≤ 10), a cyclic permutation is defined as:

        f(l, i) = ((i - 1 + 3 * (l - 1)) mod 80) + 1

    In our 0-indexed implementation, for layer (0 ≤ layer ≤ 7) and qubit (0 ≤ qubit ≤ 9), the corresponding feature
    index is computed as:

        feature_index = ((qubit + offset * layer) mod total_features)

    with offset = 3 and total_features = n_qubits * num_layers (80 by default).

    Each layer applies an R_y rotation on every qubit with an angle equal to π times the corresponding feature value.
    In addition, an entangling layer is applied after the rotations:
      - For odd layers (1-indexed odd, i.e., layer index 0,2,4,6), a ring of CNOT gates is used.
      - For even layers (1-indexed even, i.e., layer index 1,3,5,7), a ring of CZ gates is used.

    The overall unitary is given by:

        U(x) = ∏ₗ₌₁⁸ [ U_ent^(l) ⨉ (⊗₍ᵢ₌₁₎¹⁰ R_y(π · x[f(l,i)])) ],

    where U_ent^(l) is the entangling layer determined by the layer index.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 3) -> None:
        """Initialize the Cyclic Overlap Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (total features = 80).
            offset (int, optional): Cyclic permutation offset. Default is 3 (co-prime with 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.offset: int = offset
        self.total_features: int = self.n_qubits * self.num_layers  # Expected total features (80 by default)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.

        The input vector x (of shape (80,)) is encoded into an 8-layer, 10-qubit circuit.
        In each layer:
          - For each qubit, a cyclic permutation selects the feature index via:
              feature_index = ((qubit + offset * layer) mod total_features)
          - An R_y rotation is applied with angle π * x[feature_index].
          - An entangling layer is applied: a ring of CNOT gates for odd layers (1-indexed odd, i.e., layer % 2 == 0) and a ring of CZ gates for even layers (1-indexed even, i.e., layer % 2 == 1).

        Args:
            x (np.ndarray): Input data array with shape (total_features,), i.e., (80,) by default.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]})")

        for layer in range(self.num_layers):
            # Data encoding: apply R_y rotations using cyclically permuted features
            for qubit in range(self.n_qubits):
                # Compute feature index in 0-indexed form:
                # f(l, i) = ((i - 1 + 3*(l - 1)) mod 80) + 1  (1-indexed)
                # becomes: feature_index = ((qubit + offset * layer) mod total_features) in 0-indexed form
                feature_index = (qubit + self.offset * layer) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[qubit])

            # Entangling layer: use CNOT ring for odd layers (1-indexed odd, i.e. layer index 0,2,4,6)
            # and CZ ring for even layers (1-indexed even, i.e. layer index 1,3,5,7)
            if layer % 2 == 0:
                # 1-indexed odd layer: apply ring of CNOT gates
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # 1-indexed even layer: apply ring of CZ gates
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
