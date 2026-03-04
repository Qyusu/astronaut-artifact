import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisWithMidCycleReorderingAndDualOffsetFeatureMap(BaseFeatureMap):
    """Dual-Axis with Mid-Cycle Reordering and Dual-Offset Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input vector into an 8-layer quantum circuit on a 10-qubit system.
    For each layer l (1-indexed) and qubit i (1-indexed), the feature index is defined as:

      f(l, i) = (((i - 1) + δ(l) · (l - 1)) mod 80) + 1,

    where δ(l) = 7 when l is odd and δ(l) = 9 when l is even.

    In odd layers, each qubit is rotated using an R_y gate with an angle of π·x_{f(l,i)}.
    In even layers, each qubit is first rotated by R_y(π·x_{f(l,i)}) and then by R_z(π·x_{f(l,i)}),
    capturing additional phase information.

    Local entanglement is applied using a nearest-neighbor ring:
      - For odd layers, a ring of CNOT gates is used.
      - For even layers, a ring of CZ gates is employed.

    After completing the first 4 layers, a fixed qubit reordering operator P is applied to mix the encoded features.
    For example, P maps the qubit order (0, 1, ..., 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4).

    The overall unitary transformation is given by:
      U(x) = (∏_{l=1}^{4}[ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ]) · P · (∏_{l=5}^{8}[ U_ent^(l) ⊗ (⊗_{i=1}^{10} R(l,i)) ]),
    where
      R(l,i) =
        { R_y(π · x_{f(l,i)})                             if l is odd
          R_y(π · x_{f(l,i)}) · R_z(π · x_{f(l,i)})       if l is even }
    and
      U_ent^(l) =
        { ∏_{i=1}^{10} CNOT(i, (i mod 10)+1)              if l is odd
          ∏_{i=1}^{10} CZ(i, (i mod 10)+1)                if l is even }.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 9) -> None:
        """Initialize the Dual-Axis with Mid-Cycle Reordering and Dual-Offset Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8 (total features = 80).
            odd_offset (int, optional): Cyclic offset for odd layers. Default is 7.
            even_offset (int, optional): Cyclic offset for even layers. Default is 9.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.num_layers = num_layers
        self.odd_offset = odd_offset
        self.even_offset = even_offset
        self.total_features = n_qubits * num_layers  # Expected to be 80
        # Define fixed qubit reordering: map (0,1,...,9) -> (5,6,7,8,9,0,1,2,3,4)
        self.final_permutation = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Axis with Mid-Cycle Reordering and Dual-Offset Feature Map.

        Args:
            x (np.ndarray): Input feature vector with shape (80,). It should be normalized.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")

        # Process the first half of the layers (layers 1 to 4, corresponding to L = 0,1,2,3)
        for L in range(self.num_layers // 2):
            for i in range(self.n_qubits):
                if L % 2 == 0:
                    # For odd layers (l odd): use odd_offset
                    delta = self.odd_offset
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                else:
                    # For even layers (l even): use even_offset
                    delta = self.even_offset
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                    qml.RZ(phi=angle, wires=[i])
            
            # Apply local entanglement for the layer
            if L % 2 == 0:
                # Odd layers: use a CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # Even layers: use a CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Apply the fixed qubit reordering operator P after the first 4 layers
        self.apply_qubit_reordering()
        
        # Process the second half of the layers (layers 5 to 8, corresponding to L = 4,5,6,7)
        for L in range(self.num_layers // 2, self.num_layers):
            for i in range(self.n_qubits):
                if L % 2 == 0:
                    # For odd layers (l odd): use odd_offset
                    delta = self.odd_offset
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                else:
                    # For even layers (l even): use even_offset
                    delta = self.even_offset
                    feature_index = (i + delta * L) % self.total_features
                    angle = np.pi * x[feature_index]
                    qml.RY(phi=angle, wires=[i])
                    qml.RZ(phi=angle, wires=[i])
            
            # Apply local entanglement for the layer
            if L % 2 == 0:
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])

    def apply_qubit_reordering(self) -> None:
        """Apply the fixed qubit reordering operator P.

        This operator reorders the qubits by mapping the order (0, 1, ..., 9) to (5, 6, 7, 8, 9, 0, 1, 2, 3, 4) using SWAP gates.
        """
        for i in range(self.n_qubits // 2):
            qml.SWAP(wires=[i, i + self.n_qubits // 2])
