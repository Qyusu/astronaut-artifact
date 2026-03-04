import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class VarianceRankedInterLayerEntanglementFeatureMap(BaseFeatureMap):
    """Variance-Ranked Inter-Layer Entanglement Feature Map.

    This feature map first normalizes the 80-dimensional PCA-reduced input so that the rotation angles lie
    within an optimal range (scaled to [0, 2π]). It then redistributes the normalized features according to a
    fixed, variance-ranked permutation. In this permutation, each layer (of 10 qubits) gets a balanced mix of
    high-variance and low-variance components, achieved by reshaping the sorted (PCA-ordered) features.
    An adaptive scaling factor, γ, is computed from the range, standard deviation, and median of the normalized
    input. In each of the 8 layers, the circuit applies an R_X followed by an R_Z rotation (using angle = γ ·
    feature_value) on each qubit. Afterwards, an intra-layer entanglement block is applied comprising a
    ring of nearest-neighbor CNOT gates (with a wrap-around) and an additional set of next-nearest neighbor
    CNOTs. Finally, for each layer (except the last), an inter-layer entanglement block is applied to further
    mix information between successive reuploading blocks. 

    Overall, the circuit implements:

    Φ(x) = [∏_{l=0}^{7} ( ⨂_{j=0}^{9} R_X(γ · ˜x_{P(l,j)}) · R_Z(γ · ˜x_{P(l,j)}) · Ent_intra^(l) )] · Ent_inter

    where ˜x_{P(l,j)} is the normalized feature assigned to layer l and qubit j via a fixed permutation
    (derived from variance ranking),
      Ent_intra^(l) = (ring entanglement: CNOT on adjacent qubits with wrap-around,
                           plus CNOTs between qubits separated by one additional index), and
      Ent_inter = For each layer l (except the last), an extra CNOT block is added to simulate inter-layer entanglement.

    Note: Although the design conceptually involves multiple layers (each with its own qubit register), the circuit
    is executed on a 10-qubit simulator. Thus, layers are implemented sequentially (data reuploading) with additional
    entangling blocks to introduce correlations between successive layers.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, gamma: float = 1.0) -> None:
        """Initialize the Variance-Ranked Inter-Layer Entanglement Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers. The total input feature length should be n_qubits * n_layers (80 by default).
            gamma (float, optional): A multiplicative factor for the adaptive scaling factor computed from the data.
                                       The effective rotation angle will be gamma * (adaptive value).
                                       Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.gamma: float = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the variance-ranked inter-layer entanglement feature map.
        
        The process involves:
          1. Normalizing the input x so that its values are scaled to the range [0, 2π].
          2. Computing an adaptive scaling factor based on the range, standard deviation, and median of the
             normalized input.
          3. Redistributing the features using a fixed permutation derived from variance ranking. Here, the
             permutation is defined by reshaping the 80 features into an (n_layers x n_qubits) matrix and
             taking its transpose. Thus, for layer l and qubit j, the feature index is given by:
                 P(l, j) = permutation[l, j],
             where permutation = np.arange(n_qubits * n_layers).reshape(n_qubits, n_layers).T
          4. For each layer, applying an R_X gate followed by an R_Z gate on each qubit, with the rotation
             angle set to effective_gamma * (normalized feature).
          5. Applying an intra-layer entanglement block consisting of a ring of nearest-neighbor CNOTs (with wrap-around)
             and additional next-nearest neighbor CNOTs.
          6. For all but the final layer, applying an inter-layer entanglement block to simulate entanglement between successive
             layers (approximated on a single register by an extra fixed CNOT pattern).
        
        Args:
            x (np.ndarray): Input data sample with shape (n_qubits * n_layers,). Typically, 80-dimensional.
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")
        
        # Normalize the input features to [0, 2π]
        x_min: float = np.min(x)
        x_max: float = np.max(x)
        if x_max == x_min:
            # Avoid division by zero; if all features are equal, set normalized values to zero
            x_norm: np.ndarray = np.zeros_like(x)
        else:
            x_norm = (x - x_min) / (x_max - x_min) * (2 * np.pi)
        
        # Compute statistics from the normalized input for the adaptive scaling factor
        range_val: float = np.max(x_norm) - np.min(x_norm)
        std_val: float = np.std(x_norm)
        median_val: float = np.median(x_norm)
        
        # Compute adaptive scaling factor (non-trainable linear combination)
        adaptive_gamma: float = (range_val + std_val + median_val) / 3.0
        effective_gamma: float = self.gamma * adaptive_gamma
        
        # Create the fixed permutation based on variance ranking
        # Assuming that the input PCA components are variance-ranked (highest variance first), we redistribute them
        # by reshaping and transposing. The resulting permutation matrix has shape (n_layers, n_qubits), and
        # for layer l and qubit j, the index is:
        #   P(l, j) = permutation[l, j]
        permutation = np.arange(expected_length).reshape(self.n_qubits, self.n_layers).T
        
        # Process each layer sequentially
        for layer in range(self.n_layers):
            # Apply data encoding via rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index: int = int(permutation[layer, qubit])
                angle: float = effective_gamma * x_norm[feature_index]
                # Note: Using RX followed by RZ as specified in the design
                qml.RX(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            
            # Intra-layer entanglement:
            # 1. Nearest-neighbor ring entanglement
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # 2. Next-nearest neighbor entanglement
            for qubit in range(self.n_qubits - 2):
                qml.CNOT(wires=[qubit, qubit + 2])
            
            # Inter-layer entanglement (simulate connection between successive layers)
            # Since layers are implemented sequentially on the same qubits, we approximate the inter-layer entanglement
            # by applying an additional fixed entangling block between layers.
            if layer < self.n_layers - 1:
                for qubit in range(self.n_qubits):
                    # Here we use a fixed offset (e.g. 5) to mix the qubit states; this approximates connecting corresponding
                    # qubits from adjacent layers if separate registers were available.
                    target: int = (qubit + 5) % self.n_qubits
                    qml.CNOT(wires=[qubit, target])

        # Optional: One final global entanglement block can be applied if further mixing is desired.
        # For example, applying a final ring entanglement:
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
