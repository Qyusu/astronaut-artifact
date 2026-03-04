import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithStarEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Star Entanglement.

    This feature map encodes an 80-dimensional post-PCA input into a quantum circuit on 10 qubits by uniformly
    dividing the input into 4 layers. Each layer handles 20 features, where the first 10 features are used to
    perform Rx rotations and the subsequent 10 features are used for Ry rotations. Each rotation angle is computed
    as π times the normalized feature value. Following the sequential rotations, a fixed star entanglement pattern
    is applied: a designated central qubit (qubit 0) is entangled with all other qubits using CZ gates, thereby
    establishing global correlations with reduced circuit depth.

    The overall unitary is expressed as:
        U(x) = ∏ₗ₌₀³ [ E_star · ( ⊗ⱼ₌₀⁹ ( R_y(π·x_{20l+j+10}) R_x(π·x_{20l+j}) ) ) ],
    ensuring that the kernel is given by:
        K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits (default: 10).
      - scaling_factor (float): Factor to scale rotation angles (default: π).
      - num_layers (int): Number of layers (default: 4, leading to 4*20 = 80 features).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Star Entanglement.

        Args:
            n_qubits (int): Number of qubits (default is 10).
            scaling_factor (float): Scaling factor for the rotation angles (default is π).
            num_layers (int): Number of layers (default is 4, corresponding to 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Biaxial Feature Map with Star Entanglement.

        The input feature vector x is assumed to have 80 elements (4 layers × 20 features per layer).
        For each layer, the first 10 features are applied via RX rotations and the next 10 features via RY rotations,
        with each rotation angle computed as scaling_factor * feature_value. Following the rotations in each layer,
        a star entanglement is applied by using qubit 0 as the central hub to entangle with all other qubits via CZ gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per qubit) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        for layer in range(self.num_layers):
            start_index = layer * self.n_qubits * 2
            # First stage: Apply RX rotations using the first 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[start_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])

            # Second stage: Apply RY rotations using the next 10 features of the layer
            for qubit in range(self.n_qubits):
                angle_ry = self.scaling_factor * x[start_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])

            # Entanglement: Apply star entanglement with qubit 0 as the central hub
            for qubit in range(1, self.n_qubits):
                qml.CZ(wires=[0, qubit])
