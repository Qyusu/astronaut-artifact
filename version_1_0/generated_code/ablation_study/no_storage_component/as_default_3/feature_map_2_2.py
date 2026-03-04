import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CascadingHybridEntanglementReuploadingFeatureMap(BaseFeatureMap):
    """Cascading Hybrid Entanglement Reuploading Feature Map class.

    This feature map splits an 80-dimensional MNIST input into 10 groups (each with 8 features) and encodes each
    group onto a corresponding qubit via fixed, non-trainable RY rotations. Each rotation angle is computed as a
    normalized sum of the group features scaled by a pre-calibrated coefficient. The normalization (dividing by
    the square root of the group size) ensures rotation angles remain within a hardware-optimal range.

    Within each layer, two successive entanglement operations are applied:
      1. A balanced binary tree entanglement (U_tree) using CNOT gates, which captures local, pairwise correlations.
      2. A ring topology entanglement (U_ring) using CNOT gates, which enforces global connectivity.

    The circuit is built by cascading the above operations over multiple layers, enabling data reuploading and
    progressively enriching the expressivity of the quantum state.

    The rotation applied on qubit q in layer l is given by:
        theta = beta^(l)_q * (1/sqrt(|G_q|)) * (sum of features in group G_q),
    where |G_q| = 8.

    Attributes:
        n_qubits (int): Number of qubits; default is 10.
        layers (int): Number of layers in the feature map.
        beta (np.ndarray): Fixed non-trainable scaling coefficients for the RY rotations, with shape (layers, n_qubits).
                           Defaults to an array of ones if not provided.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2, beta: np.ndarray = None) -> None:
        """Initialize the Cascading Hybrid Entanglement Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 2.
            beta (np.ndarray, optional): Scaling coefficients for the RY rotations. Should have shape (layers, n_qubits).
                                           Defaults to None, in which case a default array of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

        # Ensure 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for proper feature grouping.")

        # Set default beta scaling coefficients if not provided
        if beta is None:
            self.beta: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if beta.shape != (self.layers, self.n_qubits):
                raise ValueError("beta must have shape (layers, n_qubits)")
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cascading Hybrid Entanglement Reuploading Feature Map.

        The circuit is constructed in layers. For each layer:
          1. The 80-dimensional input is divided into groups of equal size (8 features per qubit).
          2. Each qubit undergoes an RY rotation with an angle computed as
             beta^(l)_q * (1/sqrt(8)) * (sum of features in the group).
          3. A balanced binary tree entanglement (U_tree) is applied via CNOT gates.
          4. A ring topology entanglement (U_ring) is applied via CNOT gates.
          5. The process is repeated (data reuploading) over multiple layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        group_size: int = 80 // self.n_qubits  # Each group has 8 features
        normalization: float = 1.0 / np.sqrt(group_size)

        for layer in range(self.layers):
            # Stage 0: Local encoding via fixed RY rotations
            for qubit in range(self.n_qubits):
                start_index: int = qubit * group_size
                end_index: int = (qubit + 1) * group_size
                group_sum: float = float(np.sum(x[start_index:end_index]))
                angle: float = self.beta[layer, qubit] * group_sum * normalization
                qml.RY(phi=angle, wires=[qubit])
            
            # Stage 1: Apply balanced binary tree entanglement (U_tree)
            leaves = list(range(self.n_qubits))
            while len(leaves) > 1:
                new_leaves = []
                for i in range(0, len(leaves) - 1, 2):
                    control: int = leaves[i]
                    target: int = leaves[i + 1]
                    qml.CNOT(wires=[control, target])
                    new_leaves.append(control)
                if len(leaves) % 2 == 1:
                    new_leaves.append(leaves[-1])
                leaves = new_leaves
            
            # Stage 2: Apply ring topology entanglement (U_ring)
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])

            # End of current layer - the data is reuploaded in the next layer
            
        # Note: Additional hardware-aware scheduling and error mitigation techniques can further
        # improve performance on NISQ devices, but are not implemented here due to the limitations
        # of the available PennyLane operations.
