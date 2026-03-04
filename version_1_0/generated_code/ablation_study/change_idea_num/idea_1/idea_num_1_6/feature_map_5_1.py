import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class HybridCyclicFeatureMapWithModeratedInterLayerConnectivity(BaseFeatureMap):
    """Hybrid Cyclic Feature Map with Moderated Inter-Layer Connectivity.

    This feature map organizes the 80 normalized PCA features into 8 layers using a cyclic permutation.
    For each layer l (0 ≤ l ≤ 7) and qubit j (1 ≤ j ≤ 10), the assigned feature is given by:
        P(l, j) = (j - 1) * 8 + (l + 1)
    which, in 0-indexed notation, corresponds to an index of (j - 1) * 8 + l.

    Each qubit undergoes an RZ rotation followed by an RX rotation with rotation angle computed as
        angle = γ × x_{P(l,j)},
    where the adaptive scaling factor γ is defined from the input statistics as
        γ = (σ(x) + range(x) + median(x)) / 3,
    with σ(x) as the standard deviation, range(x) as max(x)-min(x), and median(x) as the median of x.

    Intra-layer entanglement is implemented by applying a ring of nearest-neighbor CNOT gates (with wrap-around)
    and an additional set of next-nearest neighbor CNOT gates. To incorporate moderated global mixing, inter-layer
    entanglement is introduced selectively by (conceptually) connecting the first qubit of each layer to the
    first qubit of the subsequent layer. Due to the reuploading implementation on a fixed 10-qubit simulator, the
    inter-layer connectivity is approximated by applying a fixed CNOT (from qubit 0 to qubit 1) after each layer
    except the final one.
    
    The overall circuit unitary is given by:

      Φ(x) = [∏_{l=0}^{7} ( ⨂_{j=1}^{10} ( R_Z(γ·x_{(j-1)*8+(l+1)}) R_X(γ·x_{(j-1)*8+(l+1)}) ) · Ent_intra^(l) ] · Ent_inter

    where
      Ent_intra^(l) = (ring of nearest-neighbor CNOTs with wrap-around) · (next-nearest neighbor CNOTs)
      Ent_inter   = ∏_{l=0}^{6} CNOT(connection approximating inter-layer entanglement).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Hybrid Cyclic Feature Map with Moderated Inter-Layer Connectivity.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers; the input feature vector must have length n_qubits * n_layers (80 by default).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hybrid Cyclic Feature Map with Moderated Inter-Layer Connectivity.

        The input x is expected to be an 80-dimensional vector (for 10 qubits and 8 layers).
        The adaptive scaling factor γ is computed from the standard deviation, range, and median of x:
            γ = (σ(x) + (max(x)-min(x)) + median(x)) / 3.
        For each layer l (from 0 to n_layers - 1) and qubit j (from 1 to n_qubits), the feature index is computed as:
            feature_idx = (j - 1) * n_layers + l
        and the rotation angle is given by γ * x[feature_idx].
        The circuit applies an RZ rotation followed by an RX rotation for each qubit.
        Intra-layer entanglement is then applied using a nearest-neighbor ring (with wrap-around) and next-nearest neighbor CNOTs.
        Finally, for all but the last layer, an inter-layer entanglement block is approximated by a fixed CNOT from qubit 0 to qubit 1.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_qubits * n_layers,).
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")
        
        # Compute adaptive scaling factor γ from the input statistics
        std_val: float = np.std(x)
        range_val: float = np.max(x) - np.min(x)
        median_val: float = np.median(x)
        gamma: float = (std_val + range_val + median_val) / 3.0
        
        # Process each layer sequentially
        for layer in range(self.n_layers):
            # For each qubit j in the layer
            for j in range(1, self.n_qubits + 1):
                # Compute feature index based on the cyclic permutation: P(l,j) = (j-1)*n_layers + (l+1), adjusted for 0-index
                feature_idx: int = (j - 1) * self.n_layers + layer
                angle: float = gamma * x[feature_idx]
                
                # Apply RZ rotation followed by RX rotation on qubit (j-1)
                qml.RZ(phi=angle, wires=[j - 1])
                qml.RX(phi=angle, wires=[j - 1])
            
            # Intra-layer entanglement
            # Nearest-neighbor ring entanglement: CNOTs between adjacent qubits with wrap-around
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # Next-nearest neighbor entanglement: CNOTs from qubit i to qubit i+2
            for qubit in range(self.n_qubits - 2):
                qml.CNOT(wires=[qubit, qubit + 2])
            
            # Moderated inter-layer entanglement
            # Approximate the connection between the first qubit of the current layer and the first qubit of the next layer.
            # Due to reuploading on a fixed register, we simulate this by applying a CNOT from qubit 0 to qubit 1 for layers 0 to n_layers-2.
            if layer < self.n_layers - 1:
                qml.CNOT(wires=[0, 1])
