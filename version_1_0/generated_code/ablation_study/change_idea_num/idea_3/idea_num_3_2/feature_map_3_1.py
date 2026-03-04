import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformHierarchicalRotationMapWithStandardRingEntanglement(BaseFeatureMap):
    """Uniform Hierarchical Rotation Map with Standard Ring Entanglement feature map.

    This feature map uniformly partitions the 80-dimensional (pre-normalized) input into 8 layers,
    each containing a set of qubit-specific features. For each layer, every qubit undergoes a paired
    rotation: first an RZ rotation and then an RX rotation, with the rotation angles determined by
    multiplying the corresponding normalized feature value by π. Optionally, a fixed permutation operator
    can be applied after the rotations to scramble qubit ordering in a predictable way.
    Following this, a standard ring entanglement is applied via a cyclic network of CNOT gates.
    An optional calibration phase (e.g., for noise mitigation) can be inserted after the entanglement step.

    The overall circuit is given by:
        Φ(x) = ∏_{l=1}^{8} [ U_ring^(l) · P · ( ⨂_{q=1}^{n_qubits} R_z(π*x_{(l-1)*n_qubits+q}) R_x(π*x_{(l-1)*n_qubits+q}) ) ] |0⟩
    where U_ring^(l) is the ring entanglement, and P is an optional fixed permutation operator.

    Hyperparameters:
        n_qubits (int): Number of qubits. Default is 10.
        apply_permutation (bool): Flag to apply a fixed permutation operator after rotations (default: True).
        apply_calibration (bool): Flag to apply an optional calibration phase after entanglement (default: False).
    """

    def __init__(self, n_qubits: int = 10, apply_permutation: bool = True, apply_calibration: bool = False) -> None:
        """Initialize the Uniform Hierarchical Rotation Map with Standard Ring Entanglement.

        Args:
            n_qubits (int): Number of qubits. Must be a divisor of 80 for proper partitioning (default: 10).
            apply_permutation (bool): Whether to apply a fixed permutation operator after rotations (default: True).
            apply_calibration (bool): Whether to apply a calibration phase after entanglement (default: False).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Ensure that the input feature vector of length 80 can be uniformly partitioned.
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must be a divisor of 80.")
        self.n_layers: int = 80 // self.n_qubits  # Number of layers
        self.apply_permutation: bool = apply_permutation
        self.apply_calibration: bool = apply_calibration
        self.feature_scale: float = np.pi  # Scaling factor for rotations

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Hierarchical Rotation Map with Standard Ring Entanglement.
        
        The 80-dimensional, pre-normalized input vector is uniformly partitioned into layers.
        In each layer l, for each qubit q, the feature at index (l*n_qubits + q) is used to compute
        a rotation angle = π * x[index]. An RZ gate followed by an RX gate is applied on the qubit.
        Optionally, a fixed permutation operator is applied, then a ring entanglement is performed via
        cyclic CNOT gates. An optional calibration phase can follow the entanglement.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each layer
        for layer in range(self.n_layers):
            # Apply paired rotations on each qubit in the layer
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                angle = self.feature_scale * x[feature_index]
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # Optionally apply a fixed permutation operator
            if self.apply_permutation:
                self._apply_permutation_operator()
            
            # Apply standard ring entanglement using a cyclic pattern of CNOT gates
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            
            # Optionally invoke a calibration phase for noise mitigation
            if self.apply_calibration:
                self._calibration_phase()

    def _apply_permutation_operator(self) -> None:
        """Apply a fixed permutation operator to scramble qubit positions in a predictable manner.

        This implementation performs a reversal permutation by swapping qubit i with qubit (n_qubits - i - 1).
        """
        for i in range(self.n_qubits // 2):
            target = self.n_qubits - i - 1
            qml.SWAP(wires=[i, target])

    def _calibration_phase(self) -> None:
        """Apply an optional calibration phase after the entanglement process.

        This is a placeholder for calibration and noise mitigation routines (e.g., bit flip tolerance,
        measurement twirling, or randomized protocols). Here, it is implemented as applying an identity
        operation on each qubit.
        """
        for q in range(self.n_qubits):
            qml.Identity(wires=q)