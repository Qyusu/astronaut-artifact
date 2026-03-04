import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithChainEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Chain Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit over a 10-qubit system.
    The 80 features are uniformly divided into 4 layers, each handling 20 features. In each layer, the 10 qubits
    undergo two successive rotations: first an RX rotation using the first 10 features of the layer, followed by an
    RY rotation using the subsequent 10 features. Each rotation angle is computed as the product of a scaling factor
    (default is π) and the normalized feature value. After the rotations in each layer, a chain entanglement
    is applied by sequentially entangling qubits using CNOT gates (entangling qubit j with qubit (j+1) for j=0,...,8).
    A pre-processing normalization step is performed on the input to ensure the features lie in the range [0,1],
    which is important for maintaining rotation angles within an optimal range for NISQ devices.

    The overall unitary is expressed as:
        U(x) = ∏ₗ₌₀³ [ E_chain · ( ⊗ⱼ₌₀⁹ ( R_y(π·x_{20l+j+10}) R_x(π·x_{20l+j}) ) ) ],
    leading to a kernel function defined by:
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10).
        scaling_factor (float): Factor to scale the rotation angles (default: π).
        num_layers (int): Number of layers (default: 4, corresponding to 4 * 20 = 80 features).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Chain Entanglement.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            scaling_factor (float): Scaling factor for rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, yielding 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Chain Entanglement.

        The input feature vector is expected to be 80-dimensional (4 layers x 20 features per layer).
        If the input is not already normalized to [0,1], a normalization step is applied. For each layer:
          1. The first 10 features of the layer are used for RX rotations on the 10 qubits.
          2. The next 10 features of the layer are applied as RY rotations immediately after the RX rotations.
          3. A chain entanglement is then applied by sequentially applying CNOT gates between adjacent qubits (from qubit 0 to 8).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per qubit) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Pre-processing normalization: ensure features lie in [0,1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        # Build the circuit layer by layer
        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            
            # Stage 1: Apply RX rotations using the first 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
            
            # Stage 2: Apply RY rotations using the next 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Chain entanglement: apply CNOT between consecutive qubits (0->1, 1->2, ..., 8->9)
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
