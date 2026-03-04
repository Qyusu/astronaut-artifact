import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingFeatureAssignmentMapWithFixedRedundancy(BaseFeatureMap):
    """Overlapping Feature Assignment Map with Fixed Redundancy.

    This feature map implements a fixed, non-trainable linear encoding of an 80-dimensional PCA-reduced
    feature vector. The 80 features are pre-transformed via a fixed linear mapping for each layer.
    Specifically, each layer l (l = 1,...,4) applies a predetermined transformation given by a
    matrix M_l (of shape (20, 80)) to replicate and select features with high mutual correlation.
    The resulting 20-dimensional vector x^(l) is then encoded on a 10-qubit subsystem by pairing
    adjacent features: for each qubit j (j = 1,...,10), an R_z rotation is applied with an angle
    π·α times the (2j − 1)-th element of x^(l), followed by an R_x rotation with an angle π·α
    times the (2j)-th element. Finally, a cyclic ring of CNOT gates is applied within the layer
    to generate local entanglement.

    The overall mapping is given by:
      |Φ(x)⟩ = ∏ₗ₌₁⁴ [ U_ring^(l) ( ⨂_{j=1}^{10} R_x(π·α · x^(l)_{2j}) R_z(π·α · x^(l)_{2j−1}) ) ] |0⟩,
    where x^(l) = M_l · x, and U_ring^(l) applies CNOT gates in a cyclic manner over the 10 qubits.

    Args:
        n_qubits (int, optional): Number of qubits per layer. Defaults to 10.
        alpha (float, optional): Scaling factor for rotation angles. Each rotation angle is computed as π * alpha * feature.
                                   Defaults to 1.0.
        Ms (Optional[List[np.ndarray]], optional): A list of 4 fixed transformation matrices, one per layer, each of shape
                                   (20, 80). These matrices implement the overlapping (redundant) feature assignment.
                                   If None, a default set is constructed using fixed selection with an overlapping shift.
                                   Defaults to None.
    """

    def __init__(self, n_qubits: int = 10, alpha: float = 1.0, Ms: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.alpha = alpha
        # Total number of raw features is assumed to be 4 * 2 * n_qubits (e.g., 80 for n_qubits = 10)
        self.total_features = 4 * 2 * self.n_qubits
        
        # Ms should be a list of 4 matrices, each of shape (20, total_features)
        if Ms is None:
            # Create a default set of transformation matrices with fixed overlapping selection.
            self.Ms = []
            # Compute 20 equally spaced indices from 0 to total_features-1
            default_indices = np.linspace(0, self.total_features - 1, 20, dtype=int)
            # Use a fixed shift per layer to achieve overlapping redundancy
            shift = 3  
            for l in range(4):
                # For layer l, shift the default indices by l*shift modulo total_features
                indices = (default_indices + l * shift) % self.total_features
                # Build a (20 x total_features) selection matrix M_l
                M_l = np.zeros((2 * self.n_qubits, self.total_features))
                for row, col in enumerate(indices):
                    M_l[row, col] = 1.0
                self.Ms.append(M_l)
        else:
            if not isinstance(Ms, list) or len(Ms) != 4:
                raise ValueError(f"Ms must be a list of 4 numpy arrays, one per layer.")
            for i, M in enumerate(Ms):
                if M.shape != (2 * self.n_qubits, self.total_features):
                    raise ValueError(f"Each transformation matrix must have shape ({2 * self.n_qubits}, {self.total_features}), but got {M.shape} for layer {i+1}.")
            self.Ms = Ms

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping Feature Assignment Map with Fixed Redundancy.
        
        The input x is expected to be a 1D numpy array of length equal to 4 * 2 * n_qubits (e.g., 80 for 10 qubits).
        For each layer l, the transformed features x^(l) = M_l · x (a 20-dimensional vector) are used to encode
        the state of a 10-qubit register. For each qubit j (with 0-indexing), an R_z rotation is applied with angle
        π * alpha * (x^(l)[2*j]) and an R_x rotation is applied with angle π * alpha * (x^(l)[2*j+1]).
        Subsequently, a cyclic ring entanglement is applied by sequentially executing CNOT gates between
        neighboring qubits.
        
        Args:
            x (np.ndarray): Input feature vector of length {0}.
        """.format(self.total_features)
        
        if len(x) != self.total_features:
            raise ValueError(f"Input feature vector length must be {self.total_features}, but got {len(x)}")
        
        num_layers = 4
        features_per_layer = 2 * self.n_qubits  # 20 features per layer
        
        # Process each layer sequentially
        for layer in range(num_layers):
            # Apply transformation: x^(l) = M_l · x
            x_layer = np.dot(self.Ms[layer], x)  # x_layer is a vector of length 20
            
            # Local encoding: for each qubit, encode two features
            for qubit in range(self.n_qubits):
                # For qubit j, the first feature (for R_z) is at position 2*j and the second (for R_x) at 2*j+1
                angle_rz = np.pi * self.alpha * x_layer[2 * qubit]
                angle_rx = np.pi * self.alpha * x_layer[2 * qubit + 1]
                qml.RZ(phi=angle_rz, wires=qubit)
                qml.RX(phi=angle_rx, wires=qubit)
            
            # Intra-layer cyclic ring entanglement: connect each qubit to its immediate neighbor (with wrap-around)
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
