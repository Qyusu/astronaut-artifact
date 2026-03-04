import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class StableCyclicFeatureMapWithSequentialRingEntanglement(BaseFeatureMap):
    """Stable Cyclic Feature Map with Sequential Ring Entanglement.

    This feature map cyclically distributes 80 normalized PCA features into 8 layers using a pure cyclic permutation.
    Specifically, for each layer l (0 ≤ l ≤ 7) and each qubit j (1 ≤ j ≤ 10), the assigned feature is obtained by
      feature_index = (j - 1) * n_layers + l
    (corresponding to the one-indexed formula (j-1)*8 + (l+1) when adjusted for zero-indexing).

    Each qubit is then encoded by applying an RZ rotation followed by an RX rotation, with the rotation angle
      angle = γ * x_feature,
    where the adaptive scaling factor γ is computed from the input statistics as
      γ = (σ(x) + range(x) + median(x)) / 3,
    with σ(x) the standard deviation, range(x) = max(x) - min(x), and median(x) the median of x.

    Intra-layer entanglement is implemented using a sequential ring of CNOT gates: first, a chain of nearest-neighbor
    CNOTs (connecting qubits 0→1, 1→2, …, 8→9), followed by a chain of next-nearest neighbor CNOTs (connecting qubits 0→2, 1→3, …, 7→9).

    Finally, controlled global feature integration is achieved by a fixed inter-layer CNOT, which links the first qubit
    (q_1) of each layer to the first qubit of the subsequent layer (i.e., for layers 0 through 6, a CNOT is applied
    to approximate CNOT(q_1^(l), q_1^(l+1))).

    Note: Although the circuit is conceptually partitioned into 8 layers, it is executed sequentially on a fixed 10-qubit
    simulator via data reuploading.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Stable Cyclic Feature Map with Sequential Ring Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers (data reuploading blocks). The input feature vector is
                                       expected to have length n_qubits * n_layers (80 features by default).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Stable Cyclic Feature Map with Sequential Ring Entanglement.

        The input x is an 80-dimensional numpy array (for 10 qubits and 8 layers). The adaptive scaling factor
        γ is computed as:
            γ = (σ(x) + (max(x) - min(x)) + median(x)) / 3.

        For each layer l from 0 to n_layers-1, each qubit j (1 ≤ j ≤ n_qubits) is encoded by applying an RZ
        rotation followed by an RX rotation, with the rotation angle set to γ multiplied by the assigned feature
        value (where the feature is selected using a cyclic permutation: feature_index = (j-1)*n_layers + l).

        Intra-layer entanglement is established in two sequential parts: first, a nearest-neighbor ring for robust local mixing,
        and then a series of next-nearest neighbor CNOTs, both applied in sequence.

        Finally, for layers 0 to n_layers-2, an inter-layer CNOT is applied to link the first qubit of the current layer 
        to that of the next, ensuring consistent global integration.

        Args:
            x (np.ndarray): Input data sample with shape (n_qubits * n_layers,).
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")

        # Compute the adaptive scaling factor gamma
        sigma = np.std(x)
        range_val = np.max(x) - np.min(x)
        median_val = np.median(x)
        gamma = (sigma + range_val + median_val) / 3.0
        
        # Process each layer sequentially (data reuploading)
        for layer in range(self.n_layers):
            # Data encoding: for each qubit j (1-indexed), compute feature index and apply rotations
            for j in range(1, self.n_qubits + 1):
                feature_idx: int = (j - 1) * self.n_layers + layer
                angle: float = gamma * x[feature_idx]
                qml.RZ(phi=angle, wires=[j - 1])
                qml.RX(phi=angle, wires=[j - 1])
            
            # Intra-layer sequential ring entanglement:
            # 1. Nearest-neighbor CNOTs (chain from qubit 0 to qubit 9)
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            # 2. Next-nearest neighbor CNOTs (chain from qubit 0 to qubit 2 up to qubit 7 to qubit 9)
            for qubit in range(self.n_qubits - 2):
                qml.CNOT(wires=[qubit, qubit + 2])
            
            # Inter-layer entanglement: for layers 0 to n_layers-2, connect the first qubit of the current layer
            # to the first qubit of the next layer (approximated via a fixed CNOT due to data reuploading)
            if layer < self.n_layers - 1:
                qml.CNOT(wires=[0, 1])
