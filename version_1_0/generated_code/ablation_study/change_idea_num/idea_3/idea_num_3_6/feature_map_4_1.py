import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithHybridGlobalPairwiseCZEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Hybrid Global-Pairwise CZ Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit on a 10-qubit system.
    The input is uniformly divided into 4 layers, each handling 20 features. In each layer, every qubit undergoes
    two sequential rotations:
      - An RX rotation with an angle computed as scaling_factor * x, using the first 10 features of the layer.
      - An RY rotation with an angle computed as scaling_factor * x, using the subsequent 10 features of the layer.
    After these rotations, the entanglement stage is applied in two parts:
      1. A pairwise ring entanglement is implemented using CZ gates connecting qubit j with qubit (j+1 mod n_qubits).
      2. A global star entanglement is applied by connecting a central qubit (qubit 0) with all other qubits via CZ gates.
    The overall unitary for each layer is given by:
        E_star · E_ring · ( ⨂₍ⱼ₌₀₎⁹ ( R_y(π·x₍₂₀ₗ₊ⱼ₊₁₀₎) R_x(π·x₍₂₀ₗ₊ⱼ₎) ) )
    and the quantum kernel is defined as:
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Factor to scale rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Hybrid Global-Pairwise CZ Entanglement.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, yielding 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Hybrid Global-Pairwise CZ Entanglement.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        If the features are not normalized to [0,1], a normalization step is applied to ensure optimal rotation angles.
        For each layer:
          1. The first 10 features are used for RX rotations on each qubit.
          2. The next 10 features are used for RY rotations on each qubit.
          3. A pairwise ring entanglement is applied by connecting each qubit j with qubit (j+1 mod n_qubits) via CZ gates.
          4. A star entanglement is applied by connecting the central qubit (qubit 0) with all other qubits via CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per qubit) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Pre-processing normalization: ensure features lie in [0,1]
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2

            # Apply RX and RY rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])

                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

            # Apply pairwise ring entanglement using CZ gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])

            # Apply global star entanglement: entangle central qubit (qubit 0) with all other qubits
            for qubit in range(1, self.n_qubits):
                qml.CZ(wires=[0, qubit])
