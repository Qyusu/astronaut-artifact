import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Rotating-Star Overlap Feature Map.

    This feature map divides the 80-dimensional input (after PCA reduction) into 15 overlapping layers via a sliding window.
    In each layer, 10 features are extracted with a step size of 5 between successive layers. For even-indexed layers,
    the encoding applies RX followed by RY rotations, while for odd-indexed layers RX is followed by RZ rotations.
    The rotation angles are computed as linear functions of the corresponding feature value scaled by its fixed PCA
    variance factor and by constant factors alpha, beta, and gamma.

    Immediately following the rotation block, a composite entanglement operation is applied in two stages:
      Stage 1: A ring connectivity entangler consisting of a nearest-neighbor ring of CNOT gates, augmented with
               additional long-range CNOT connections between qubits separated by half the number of qubits.
      Stage 2: A rotating-star entanglement unit where the hub qubit rotates with each layer according to
               h(l) = ((l mod n_qubits) + 1) mod n_qubits, and this hub is entangled with all other qubits via CNOTs.

    This design ensures that each qubit has an opportunity to serve as the central hub over the different layers,
    thereby promoting both local and global correlations in the encoded quantum state.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, variance_factors: np.ndarray = None) -> None:
        """Initialize the Rotating-Star Overlap Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation in even layers. Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation in odd layers. Defaults to 1.0.
            variance_factors (np.ndarray, optional): Array of fixed PCA variance factors (length should be 80).
                If None, an array of ones is used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

        # Sliding window parameters: window size equals the number of qubits (10 features per layer) and step size is fixed at 5.
        self.window_size: int = n_qubits
        self.step: int = 5

        # Set PCA variance factors; if not provided, default to an array of ones for an 80-dimensional input.
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(80)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Rotating-Star Overlap Feature Map.

        The 80-dimensional input is segmented into 15 overlapping layers using a sliding window. For layer l (0 <= l < 15):
          - Each qubit j (0 <= j < n_qubits) encodes a feature from the input located at index s(l,j) = 5*l + j.
          - All layers first apply an RX rotation with an angle computed as: alpha * variance * feature_value.
          - Even layers then apply an RY rotation (angle = beta * variance * feature_value), while odd layers apply
            an RZ rotation (angle = gamma * variance * feature_value).
          - Following the rotations, a composite entanglement block is applied:
              Stage 1 (Ring and Long-Range Entanglement):
                * A ring of nearest-neighbor CNOT gates is applied by entangling each qubit with its next neighbor in a ring.
                * Additional long-range entanglement is introduced by applying CNOT gates between qubits separated by half
                  the total number of qubits.
              Stage 2 (Rotating-Star Entanglement):
                * The hub qubit is chosen as: hub = ((l mod n_qubits) + 1) mod n_qubits. This ensures a rotating hub over layers.
                * A CNOT gate is applied from the hub to every other qubit.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Determine the number of sliding window layers
        num_layers: int = (x.shape[0] - self.window_size) // self.step + 1

        for layer in range(num_layers):
            # Encode features on each qubit for the current layer
            for qubit in range(self.n_qubits):
                # Compute the corresponding feature index: s(layer, qubit) = 5 * layer + qubit
                feature_idx: int = self.step * layer + qubit
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # Apply RX rotation for all layers
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=qubit)

                # Apply RY for even layers or RZ for odd layers
                if layer % 2 == 0:
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=qubit)
                else:
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=qubit)

            # Composite Entanglement Block
            # Stage 1: Ring and long-range entanglement
            # 1a: Nearest-neighbor ring using CNOT gates
            for i in range(self.n_qubits):
                next_wire: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_wire])

            # 1b: Additional long-range connections between qubits separated by half the number of qubits
            half: int = self.n_qubits // 2
            for i in range(half):
                target_wire: int = i + half
                qml.CNOT(wires=[i, target_wire])

            # Stage 2: Rotating-star entanglement
            # Determine the hub qubit for this layer. Note: Adjusting for 0-indexed wires.
            hub: int = ((layer % self.n_qubits) + 1) % self.n_qubits
            for i in range(self.n_qubits):
                if i != hub:
                    qml.CNOT(wires=[hub, i])