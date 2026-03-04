import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed

class LayeredDistributedRotationMap(BaseFeatureMap):
    """Layered Distributed Rotation Map feature map.

    This feature map partitions the 80-dimensional input into 8 groups of 10 features.
    For each layer, each qubit undergoes an RZ and an RX rotation with angles scaled by π,
    followed by an optional fixed permutation operator (implemented via SWAP gates) and an
    entanglement layer using a ring of CNOT gates (cyclic connectivity).

    The resulting state is used for QSVM kernel evaluations.
    
    Hyperparameters:
        n_qubits (int): number of qubits (default: 10).
        n_layers (int): number of layers (default: 8). Each layer uses n_qubits features, so total features = n_layers * n_qubits.
        apply_permutation (bool): whether to apply a fixed permutation operator between rotations and entanglement (default: True).
        feature_scale (float): scaling factor for input features (default: np.pi).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, apply_permutation: bool = True, feature_scale: float = np.pi) -> None:
        """Initialize the Layered Distributed Rotation Map feature map.

        Args:
            n_qubits (int): number of qubits. Default is 10.
            n_layers (int): number of layers. Default is 8.
            apply_permutation (bool): flag to apply a fixed permutation operator. Default is True.
            feature_scale (float): scaling factor for the rotation angles. Default is np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.apply_permutation = apply_permutation
        self.feature_scale = feature_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Layered Distributed Rotation Map feature map.

        The function partitions the input x (shape: (80,)) into n_layers groups and applies a
        series of rotations, optional permutation, and entangling CNOT rings per layer.

        Args:
            x (np.ndarray): input data with shape (n_layers * n_qubits, )
        """
        # Validate input dimensions
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input feature vector must have {expected_features} elements, but got {x.shape[0]}.")

        # Process each layer
        for layer in range(self.n_layers):
            # Apply rotations: RZ then RX for each qubit
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                angle = self.feature_scale * x[feature_index]
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # Optionally, apply the fixed permutation operator
            if self.apply_permutation:
                self._apply_permutation_operator()
            
            # Apply entanglement layer using a ring of CNOT gates
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

    def _apply_permutation_operator(self) -> None:
        """Apply a fixed permutation operator using SWAP gates to reorder the qubits.

        This implementation uses a simple reversal permutation: it swaps qubit i with qubit (n_qubits - i - 1).
        """
        # For a reversal permutation, swap qubits pairwise
        for i in range(self.n_qubits // 2):
            target = self.n_qubits - i - 1
            qml.SWAP(wires=[i, target])
