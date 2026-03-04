import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisRotationFeatureMap(BaseFeatureMap):
    """Dual-Axis Rotation Feature Map.

    This feature map encodes an 80-dimensional input vector into an 8-layer quantum circuit on a 10-qubit system.
    The input is assumed to be normalized to the [0, 1] interval so that the linear scaling (π · x) is effective.
    
    The encoding is performed over 8 layers using a fixed cyclic permutation to assign features to qubits. For each layer l (1 ≤ l ≤ 8) and qubit i (1 ≤ i ≤ 10),
    the feature index is determined by:

        f(l, i) = (((i - 1) + 7 * (l - 1)) mod 80) + 1

    In a 0-indexed implementation (with layer index L = l - 1 and qubit index i from 0 to 9), this becomes:

        feature_index = (i + 7 * L) mod 80

    In each layer:
      - Every qubit is rotated by an R_y gate with angle π · x[feature_index].
      - In even layers (l even, corresponding to L odd), an additional R_z rotation with the same angle is applied immediately after the R_y rotation to incorporate phase information.

    After the rotations, a local entanglement layer is applied with an alternating pattern:
      - For odd layers (l odd, i.e. L even), a ring of CNOT gates is used to entangle each qubit with its nearest neighbor.
      - For even layers (l even, i.e. L odd), a ring of CZ gates is applied instead.

    The overall unitary transformation is given by:

        U(x) = ∏ₗ₌₁⁸ [ U_ent^(l) ⋅ ( ⊗₍ᵢ₌₁₎¹⁰ ( R_y(π · x[f(l, i)]) ⋅ Θ(l) ) ) ],

    where for odd layers, Θ(l) is the identity, and for even layers, Θ(l) = R_z(π · x[f(l, i)]).
    """
    
    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 7) -> None:
        """Initialize the Dual-Axis Rotation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
            offset (int, optional): Fixed cyclic offset used for feature indexing. Default is 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.offset = offset
        self.total_features = n_qubits * num_layers
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Axis Rotation Feature Map.
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,). It should be normalized to the [0, 1] interval.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Loop over each layer (0-indexed layers: L = 0, 1, ..., 7)
        for L in range(self.num_layers):
            # Data encoding: apply rotations on each qubit based on cyclically permuted features
            for i in range(self.n_qubits):
                feature_index = (i + self.offset * L) % self.total_features
                angle = np.pi * x[feature_index]
                # Apply R_y rotation on qubit i
                qml.RY(phi=angle, wires=[i])
                # For even layers (l even, corresponding to L odd), apply an additional R_z rotation
                if L % 2 == 1:
                    qml.RZ(phi=angle, wires=[i])
            
            # Local entanglement: apply alternating entanglement patterns
            if L % 2 == 0:
                # For odd layers (l odd, L even): use a CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # For even layers (l even, L odd): use a CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
