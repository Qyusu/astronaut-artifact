import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicReuploadingGoldenRatioMultiSkipFeatureMap(BaseFeatureMap):
    """Cyclic Re-uploading with Golden Ratio Phase and Multi-Skip Entanglement Feature Map.

    This feature map embeds an 80-dimensional normalized input (PCA-reduced MNIST data) onto a quantum state
    using a cyclic re-uploading scheme over 10 qubits. For each qubit, 8 features are encoded sequentially.
    Each feature is encoded by applying an RY rotation followed immediately by an RZ rotation. The RY rotation
    uses an angle of π multiplied by the feature value. The subsequent RZ rotation uses an angle of π multiplied by
    the feature value and further scaled by a factor that depends on the qubit index:
      - For qubits with odd index (i.e. q1, q3, ... corresponding to wire index 0, 2, ... in human labeling),
        the factor is 1.
      - For qubits with even index (i.e. q2, q4, ... corresponding to wire index 1, 3, ...), the factor is the
        golden ratio φ = (1 + √5)/2, approximately 1.618.

    After the data embedding, a multi-skip entanglement layer is applied. This layer is constructed as the product of:
      - A ring entanglement: each qubit is entangled with its immediate neighbor using CNOT gates.
      - A skip connection with offset 2: each qubit is entangled with the qubit 2 positions ahead (modulo 10).
      - A skip connection with offset 4: each qubit is entangled with the qubit 4 positions ahead (modulo 10).

    The overall unitary is defined as:
        U(x) = ∏ₗ₌₁ᴸ [ E_multi · ⨂₍ᵢ₌₁₎¹⁰ ∏₍ⱼ₌₀₎⁷ ( R_z(f(i) · π · x₍ᵢ+10j₎)  R_y(π · x₍ᵢ+10j₎) ) ],
    where f(i) = 1 for odd-indexed qubits and f(i) = φ for even-indexed qubits.

    Attributes:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        layers (int): Number of cyclic re-uploading layers (default is 2).

    Note:
        The input x must be a one-dimensional numpy array of shape (80,), with each element normalized to [0.0, 1.0].
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the quantum circuit. Defaults to 10.
            layers (int, optional): Number of cyclic re-uploading layers in the circuit. Defaults to 2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        # Golden ratio φ = (1 + √5) / 2
        self.golden_ratio: float = (1 + np.sqrt(5)) / 2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        For each of the L layers, the circuit performs:
          1. Cyclic re-uploading data embedding:
             For each qubit i (0 to n_qubits-1) and for each of its assigned features (8 in total),
             apply an RY rotation with angle π*x followed by an RZ rotation with angle f(i+1)*π*x, where
             f(i+1) = 1 if (i+1) is odd and f(i+1) = φ (golden ratio) if (i+1) is even.

          2. Multi-skip entanglement:
             - Ring entanglement: Connect each qubit to its nearest neighbor.
             - Skip entanglement with offset 2: Connect each qubit to the qubit 2 positions ahead (cyclically).
             - Skip entanglement with offset 4: Connect each qubit to the qubit 4 positions ahead (cyclically).

        Args:
            x (np.ndarray): 1D input array of shape (80,) with values in [0.0, 1.0].
        """
        n_features: int = x.shape[0]
        # With 80 features and n_qubits qubits, each qubit is assigned 80/n_qubits rotations (expected to be 8).
        rotations_per_qubit: int = n_features // self.n_qubits

        # Iterate over each cyclic re-uploading layer
        for layer in range(self.layers):
            # Data embedding block
            for qubit in range(self.n_qubits):
                # Determine the phase factor based on qubit index (mapping to human count: qubit index + 1)
                if (qubit + 1) % 2 == 1:
                    phase_factor = 1.0
                else:
                    phase_factor = self.golden_ratio

                for j in range(rotations_per_qubit):
                    feature_index: int = qubit + self.n_qubits * j
                    feature_value: float = x[feature_index]
                    # RY rotation with angle π * feature_value
                    angle_ry: float = np.pi * feature_value
                    qml.RY(phi=angle_ry, wires=[qubit])
                    
                    # RZ rotation with angle phase_factor * π * feature_value
                    angle_rz: float = phase_factor * np.pi * feature_value
                    qml.RZ(phi=angle_rz, wires=[qubit])

            # Multi-skip entanglement block
            # 1. Standard ring entanglement: connect each qubit with its immediate neighbor
            for i in range(self.n_qubits):
                target: int = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # 2. Skip connection with offset 2: each qubit with the qubit 2 positions ahead
            for i in range(self.n_qubits):
                target: int = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, target])
            
            # 3. Skip connection with offset 4: each qubit with the qubit 4 positions ahead
            for i in range(self.n_qubits):
                target: int = (i + 4) % self.n_qubits
                qml.CNOT(wires=[i, target])
