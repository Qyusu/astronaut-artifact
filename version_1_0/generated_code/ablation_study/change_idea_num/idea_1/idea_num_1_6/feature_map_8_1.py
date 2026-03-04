import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class CyclicHybridPermutationWithEnhancedScalingAndOptimizedEntanglementFeatureMap(BaseFeatureMap):
    """Cyclic Hybrid Permutation with Enhanced Scaling and Optimized Entanglement Feature Map.

    This feature map distributes 80 normalized PCA features into 8 layers (each corresponding to a data reuploading block
    on a 10-qubit device) using a cyclic-hybrid permutation. For each layer l (0 ≤ l ≤ 7) and qubit j (1 ≤ j ≤ 10),
    the initially assigned feature is given by the cyclic formula:
        original_index = (j - 1) * n_layers + l
    A cyclic shift (by l positions) is then applied to the list of indices so that the highest variance feature in the layer
    (by virtue of PCA ordering) rotates among different qubit positions across layers.

    Each qubit is encoded by applying an RZ rotation followed by an RX rotation, with a rotation angle computed as
        angle = γ * x_feature,
    where the adaptive scaling factor is determined by the statistics of the input x as
        γ = (σ(x) + range(x) + median(x) + MAD(x)) / 4,
    and MAD(x) is the median absolute deviation of x.

    Intra-layer entanglement is implemented using a ring structure of CNOT gates with both nearest-neighbor and
    next-nearest neighbor connections. These entangling operations are organized into parallelizable groups (conceptually)
    to optimize circuit depth. Global (inter-layer) entanglement is approximated by applying a fixed inter-layer CNOT
    that connects the first qubit of the current layer with that of the subsequent layer.

    Note: Although the circuit is defined in terms of layers, it is executed on a fixed 10-qubit simulator using a
    data reuploading strategy.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers (data reuploading blocks). The input feature vector should have
                                      length n_qubits * n_layers (80 by default).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        Args:
            x (np.ndarray): Input data sample with shape (n_qubits * n_layers,).
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")
        
        # Compute statistical measures for adaptive scaling
        std_val: float = np.std(x)
        range_val: float = np.max(x) - np.min(x)
        median_val: float = np.median(x)
        # Compute Median Absolute Deviation (MAD)
        mad_val: float = np.median(np.abs(x - median_val))
        
        # Compute adaptive scaling factor gamma
        gamma: float = (std_val + range_val + median_val + mad_val) / 4.0
        
        # Process each layer
        for layer in range(self.n_layers):
            # Original cyclic assignment: for qubit j (1-indexed), index = (j-1)*n_layers + layer
            orig_indices = [(j - 1) * self.n_layers + layer for j in range(1, self.n_qubits + 1)]
            
            # Apply a cyclic-hybrid permutation: perform a cyclic shift by 'layer' positions
            shift: int = layer % self.n_qubits
            permuted_indices = orig_indices[shift:] + orig_indices[:shift]
            
            # Data encoding: for each qubit, apply RZ followed by RX with angle = gamma * (assigned feature)
            for qubit in range(self.n_qubits):
                feature_idx: int = permuted_indices[qubit]
                angle: float = gamma * x[feature_idx]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Intra-layer entanglement (optimized and parallelized groups)
            # Nearest-neighbor entanglement: Apply CNOTs in two disjoint groups
            for q in [0, 2, 4, 6, 8]:
                if q + 1 < self.n_qubits:
                    qml.CNOT(wires=[q, q + 1])
            for q in [1, 3, 5, 7]:
                if q + 1 < self.n_qubits:
                    qml.CNOT(wires=[q, q + 1])
            # Wrap-around CNOT for the ring structure
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # Next-nearest neighbor entanglement: Apply CNOTs in two disjoint groups
            for q in range(0, self.n_qubits - 2, 2):
                qml.CNOT(wires=[q, q + 2])
            for q in range(1, self.n_qubits - 2, 2):
                qml.CNOT(wires=[q, q + 2])
            
            # Inter-layer entanglement: For layers 0 to n_layers-2, apply a fixed CNOT connecting the first qubit
            # of the current layer to the first qubit of the next layer (approximated via reuploading).
            if layer < self.n_layers - 1:
                qml.CNOT(wires=[0, 1])
