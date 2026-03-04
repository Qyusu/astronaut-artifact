import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class PureCyclicAndSimplifiedEntanglementFeatureMap(BaseFeatureMap):
    """Pure Cyclic and Simplified Entanglement Feature Map.

    This feature map cyclically distributes 80 normalized PCA features into 8 layers such that each layer
    (corresponding to a reuploading block on a 10-qubit device) receives a unique and evenly balanced subset
    of features. For each layer l (0 ≤ l ≤ 7) and qubit j (1 ≤ j ≤ 10), the feature used is given by:
        P(l, j) = (j-1)*8 + (l+1),
    which in 0-indexed Python notation is implemented as (j-1)*8 + l, since l ranges from 0 to 7.

    Each qubit then undergoes an RZ rotation followed by an RX rotation, with the rotation angles computed as
        angle = γ × x_feature,
    where the adaptive scaling factor γ is computed from the input statistics as
        γ = (σ(x) + range(x) + median(x)) / 3,
    with σ(x) being the standard deviation, range(x) = max(x) - min(x), and median(x) the median of x.

    Intra-layer entanglement is achieved using a ring topology of CNOT gates: first a ring of nearest-neighbor
    CNOTs (with a wrap-around from the last qubit back to the first) followed by next-nearest neighbor CNOTs.
    Additionally, a fixed inter-layer CNOT connecting the first qubit of each layer (approximated via reuploading)
    to the first qubit of the subsequent layer is applied for controlled global connectivity.

    Overall, the circuit implements:

      Φ(x) = ∏ₗ₌₀⁷ [ ( ⊗ⱼ₌₁¹⁰ R_Z(γ · x_{(j-1)*8+(l+1)}) R_X(γ · x_{(j-1)*8+(l+1)}) ) · Ent_intra^(l) ] · Ent_inter,

    where
      Ent_intra^(l) = ∏₍ⱼ₌₁₎⁹ CNOT(q_j^(l), q_{j+1}^(l)) · ∏₍ⱼ₌₁₎⁸ CNOT(q_j^(l), q_{j+2}^(l)),
      Ent_inter   = ∏ₗ₌₀⁶ CNOT(q_1^(l), q_1^(l+1)).

    Note: Although the circuit is defined over multiple layers conceptually, it is executed on a fixed 10-qubit
    simulator using a data reuploading strategy.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Pure Cyclic and Simplified Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers (data reuploading blocks). The input feature vector
                                      is expected to have length n_qubits * n_layers (80 by default).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Pure Cyclic and Simplified Entanglement Feature Map.

        The input x is an 80-dimensional numpy array (for 10 qubits and 8 layers). It is assumed that x is normalized.
        The adaptive scaling factor γ is computed as:
          γ = (σ(x) + (max(x) - min(x)) + median(x)) / 3.

        For each layer (l = 0, …, 7):
          1. For each qubit j (from 1 to 10), the feature is selected using the cyclic index:
             feature_idx = (j - 1) * n_layers + l
          2. The qubit is rotated by RZ and then RX by an angle equal to γ multiplied by the feature value.
          3. Intra-layer entanglement is applied using a ring of nearest-neighbor CNOTs (with wrap-around)
             and additional next-nearest neighbor CNOTs.
          4. For layers 0 to n_layers-2, a fixed inter-layer entanglement CNOT is applied to approximate
             global connectivity (connecting the first qubit of the current layer to that of the next layer).

        Args:
            x (np.ndarray): Input data sample with shape (n_qubits * n_layers,).
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")

        # Calculate the adaptive scaling factor γ
        std_val: float = np.std(x)
        range_val: float = np.max(x) - np.min(x)
        median_val: float = np.median(x)
        gamma: float = (std_val + range_val + median_val) / 3.0
        
        # Process each layer sequentially (data reuploading across the same qubits)
        for layer in range(self.n_layers):
            # For each qubit j (using 1-indexed notation for clarity)
            for j in range(1, self.n_qubits + 1):
                # Compute the feature index using the cyclic distribution
                # Formula: (j-1)*n_layers + (l+1) in one-index, adjusted to 0-index: (j-1)*n_layers + l
                feature_idx: int = (j - 1) * self.n_layers + layer
                angle: float = gamma * x[feature_idx]
                
                # Apply the rotations: first RZ, then RX
                qml.RZ(phi=angle, wires=[j - 1])
                qml.RX(phi=angle, wires=[j - 1])
            
            # Intra-layer entanglement:
            # a) Nearest-neighbor ring: CNOTs between adjacent qubits and wrap-around from last to first
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # b) Next-nearest neighbor CNOTs: from qubit i to qubit i+2
            for qubit in range(self.n_qubits - 2):
                qml.CNOT(wires=[qubit, qubit + 2])
            
            # Inter-layer entanglement:
            # For layers 0 to n_layers-2, approximate the connection between the first qubit of the current layer
            # and the first qubit of the next layer by applying a fixed CNOT. Due to reuploading, this simulates the
            # intended inter-layer CNOT: CNOT(q_1^(l), q_1^(l+1)).
            if layer < self.n_layers - 1:
                qml.CNOT(wires=[0, 1])
