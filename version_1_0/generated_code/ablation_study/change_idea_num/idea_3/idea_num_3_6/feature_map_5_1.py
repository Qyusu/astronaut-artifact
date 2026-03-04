import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialFeatureMapWithUniformRingCZEntanglement(BaseFeatureMap):
    """Biaxial Feature Map with Uniform Ring CZ Entanglement.

    This feature map encodes an 80-dimensional input vector (post-PCA) into a quantum circuit on a 10-qubit system.
    The input is uniformly divided into 4 layers, each responsible for 20 features. Within each layer, every qubit
    undergoes two sequential rotations:
      - An RX rotation with an angle equal to scaling_factor * feature (using one of the first 10 features of the layer).
      - An RY rotation with an angle equal to scaling_factor * feature (using one of the subsequent 10 features).
    Here, scaling_factor defaults to π so that each rotation is implemented as π multiplied by the normalized
    feature value. After these linear, non-trainable operations, a uniform ring entanglement layer is applied.
    In this layer, hardware-native CZ gates connect qubit j to qubit (j+1) mod n_qubits, forming a closed loop
    that enforces local inter-qubit correlations without over-entangling the quantum state.

    The overall unitary operation for the feature map is given by:
      U(x) = ∏ₗ₌₀³ [ (∏ⱼ₌₀⁹ CZ(qⱼ, q₍ⱼ₊₁₎ₘₒd₁₀)) · (⊗ⱼ₌₀⁹ ( R_y(π·x₍₂₀ₗ₊ⱼ₊₁₀₎) R_x(π·x₍₂₀ₗ₊ⱼ₎) )) ],
    which leads to the kernel
      K(x,x') = |⟨Φ(x)|Φ(x')⟩|².

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit (default: 10).
      - scaling_factor (float): Factor to scale the rotation angles (default: π).
      - num_layers (int): Number of layers, set to 4 by default (yielding 80 features overall).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Feature Map with Uniform Ring CZ Entanglement.

        Args:
            n_qubits (int): Number of qubits in the circuit (default: 10).
            scaling_factor (float): Scaling factor for the rotation angles (default: π).
            num_layers (int): Number of layers (default: 4, corresponding to 80 features overall).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Biaxial Feature Map with Uniform Ring CZ Entanglement.

        The input feature vector x is assumed to be 80-dimensional (4 layers × 20 features per layer).
        For each layer l (0 ≤ l < 4):
          1. Extract a block of 20 features from x.
          2. For each qubit j (0 ≤ j < 10):
             a. Apply RX rotation with angle = scaling_factor * x[20*l + j].
             b. Apply RY rotation with angle = scaling_factor * x[20*l + j + 10].
          3. Apply uniform ring entanglement by adding CZ gates connecting qubit j to qubit (j+1) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        required_length = self.num_layers * self.n_qubits * 2  # 4 layers * (10 qubits * 2 features per layer) = 80
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, but got {len(x)}.")

        # Optional: Normalize x to [0, 1] if not already normalized
        if np.min(x) < 0 or np.max(x) > 1:
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + 1e-8)

        for layer in range(self.num_layers):
            base_index = layer * self.n_qubits * 2
            # Apply sequential RX and RY rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                angle_rx = self.scaling_factor * x[base_index + qubit]
                qml.RX(phi=angle_rx, wires=[qubit])
                angle_ry = self.scaling_factor * x[base_index + self.n_qubits + qubit]
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply uniform ring entanglement using CZ gates
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
