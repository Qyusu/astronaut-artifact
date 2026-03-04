import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedScheduleGlobalReUploadingMap(BaseFeatureMap):
    """Fixed Schedule Global Re-uploading Map feature map.

    This feature map divides the 80 PCA-reduced input features into 8 sequential layers for a 10-qubit device.
    In each layer, every qubit is rotated by RY and RX gates. The rotation angles are computed as a linear function
    of the associated feature value, scaled by a non-trainable PCA variance factor (emphasizing high-variance
    features). After the rotations, a local entanglement operation implemented as a ring of CNOT gates is applied
    to capture local interactions. Additionally, a fixed cyclic permutation operator is executed via SWAP gates
    to systematically rotate the feature-to-qubit mapping across layers. Finally, a global entanglement block
    (with all-to-all CZ connectivity) is injected after every two layers (i.e., layers 2, 4, 6, and 8) to ensure
    non-local correlation mixing.

    The overall circuit is described by:

        |Φ(x)⟩ = ∏(l=1)^8 [ (I + δ_even(l) U_global) · U_ring · U_perm^(l) · ⨂_(j=1)^10 ( R_y(γ λ_{f(l,j)} x_{f(l,j)}) R_x(β λ_{f(l,j)} x_{f(l,j)}) ) ] |0⟩^(⊗10),

    where δ_even(l) = 1 if l is even (i.e., for layers 2, 4, 6, and 8) and 0 otherwise, U_global is the
    all-to-all CZ entanglement operator, and U_perm^(l) is a fixed cyclic permutation operator that reassigns
    feature indices across layers.

    Hyperparameters:
      n_qubits: int
          Number of qubits (default is 10).
      layers: int
          Number of layers (default is 8, yielding 80 feature encodings).
      gamma: float
          Scaling factor for the RY rotations (default is 1.0).
      beta: float
          Scaling factor for the RX rotations (default is 1.0).
      variance: np.ndarray or None
          Non-trainable PCA variance factors for each feature (expected shape (80,)). If None, a vector of ones is used.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, gamma: float = 1.0, beta: float = 1.0, variance: np.ndarray = None) -> None:
        """Initialize the Fixed Schedule Global Re-uploading Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the device. Default is 10.
            layers (int, optional): Number of encoding layers. Default is 8.
            gamma (float, optional): Scaling factor for the RY rotations. Default is 1.0.
            beta (float, optional): Scaling factor for the RX rotations. Default is 1.0.
            variance (np.ndarray, optional): PCA variance factors (shape (80,)). If None, a vector of ones is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.gamma: float = gamma
        self.beta: float = beta

        # Set PCA variance factors; if not provided, use ones
        if variance is None:
            self.variance = np.ones(80)
        else:
            self.variance = variance

        if self.variance.shape[0] != 80:
            raise ValueError("Variance array must have 80 elements.")

        total_features = self.n_qubits * self.layers
        if total_features != 80:
            print(f"Warning: n_qubits * layers = {total_features} != 80. The input features will be cycled accordingly.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Fixed Schedule Global Re-uploading Map quantum circuit.

        For each layer l (0 ≤ l < layers), the following operations are executed in sequence:
          1. Data Encoding: For each qubit j, apply RY and RX rotations with angles computed as:
               angle_RY = gamma * variance[f(l,j)] * x[f(l,j)]
               angle_RX = beta * variance[f(l,j)] * x[f(l,j)]
             Here, the feature index mapping f(l,j) is defined via a fixed cyclic permutation:
               f(l, j) = l * n_qubits + ((j + l) mod n_qubits),
             ensuring that high-variance features rotate among qubits across layers.
          2. Fixed Permutation: Apply a cyclic permutation operator U_perm^(l) implemented with a series of SWAP gates.
          3. Local Entanglement: Apply a ring of CNOT gates (U_ring) connecting each qubit to its nearest neighbor.
          4. Global Entanglement: If (l+1) is even (i.e., for layers 2, 4, 6, and 8), apply a global entanglement operator
             U_global, which implements full all-to-all CZ connectivity.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each element normalized to [0.0, 1.0].
        """
        num_features = len(x)  # Expected to be 80

        for l in range(self.layers):
            # Step 1: Data encoding via RY and RX rotations with fixed cyclic feature assignment
            for j in range(self.n_qubits):
                # Fixed cyclic permutation mapping: f(l,j) = l*n_qubits + ((j + l) mod n_qubits)
                permuted_index = (j + l) % self.n_qubits
                feature_index = l * self.n_qubits + permuted_index
                if feature_index >= num_features:
                    feature_index = feature_index % num_features

                angle_ry = self.gamma * self.variance[feature_index] * x[feature_index]
                angle_rx = self.beta * self.variance[feature_index] * x[feature_index]
                qml.RY(phi=angle_ry, wires=[j])
                qml.RX(phi=angle_rx, wires=[j])
            
            # Step 2: Apply fixed cyclic permutation operator U_perm^(l) via SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
            
            # Step 3: Apply local entanglement block U_ring using a ring of CNOT gates
            for i in range(self.n_qubits):
                next_i = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_i])
            
            # Step 4: Inject global entanglement block U_global after every two layers (i.e., if (l+1) is even)
            if (l + 1) % 2 == 0:
                for i in range(self.n_qubits - 1):
                    for k in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, k])
