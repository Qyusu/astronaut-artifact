import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class implementing the Alternating Varied Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into 8 layers, with each layer handling 10 features.
    In even-numbered layers, each qubit is rotated with a RY rotation followed by a RX rotation,
    where the angles are given by beta * v * x and alpha * v * x respectively (v being the PCA variance factor).
    The entanglement block for even layers applies a ring of CNOT gates (nearest-neighbor entanglement)
    followed by additional long-range CNOT links connecting qubits separated by half the total qubit count.
    In odd-numbered layers, the rotation pair is instead RZ (with angle gamma * v * x) then RX (angle alpha * v * x),
    and the entanglement block employs a ring of CZ gates with extra non-nearest-neighbor CZ links.

    The design is fixed and non-trainable, making it suitable for robust kernel computation on quantum devices.
    """

    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, variance_factors: np.ndarray = None) -> None:
        """Initialize the Seed feature map class.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for this feature map).
            alpha (float, optional): Scaling parameter for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling parameter for the RY rotation in even layers. Defaults to 1.0.
            gamma (float, optional): Scaling parameter for the RZ rotation in odd layers. Defaults to 1.0.
            variance_factors (np.ndarray, optional): Array of PCA variance factors (length 80) for scaling the input features.
                If None, an array of ones will be used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma

        # If no PCA variance factors are provided, default to an array of ones of length 80
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(80)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Alternating Varied Entanglement Feature Map.

        The 80-dimensional input is partitioned into 8 layers (each with 10 features).
        For even layers, each qubit undergoes a RY rotation then a RX rotation;
        for odd layers, a RZ rotation followed by a RX rotation is applied.
        Immediately after the rotations, an entanglement block is applied:
          - Even layers: a ring of CNOT gates followed by long-range CNOTs connecting qubits separated by half the qubit count.
          - Odd layers: a ring of CZ gates followed by long-range CZs with the same separation.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # There are 8 layers since the input has 80 features and each layer uses 10 features
        num_layers: int = 8

        for layer in range(num_layers):
            # Determine the starting index for the current layer's features
            start_idx: int = layer * self.n_qubits
            # Extract the 10 features for this layer
            layer_features: np.ndarray = x[start_idx : start_idx + self.n_qubits]

            # Apply single-qubit rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                # Global index for the feature and its corresponding variance factor
                feature_idx: int = start_idx + qubit
                variance: float = self.variance_factors[feature_idx]
                feature_value: float = layer_features[qubit]

                if layer % 2 == 0:
                    # Even layer: apply RY followed by RX
                    angle_ry: float = self.beta * variance * feature_value
                    angle_rx: float = self.alpha * variance * feature_value
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RX(phi=angle_rx, wires=[qubit])
                else:
                    # Odd layer: apply RZ followed by RX
                    angle_rz: float = self.gamma * variance * feature_value
                    angle_rx: float = self.alpha * variance * feature_value
                    qml.RZ(phi=angle_rz, wires=[qubit])
                    qml.RX(phi=angle_rx, wires=[qubit])

            # Apply the entanglement block for the current layer
            if layer % 2 == 0:
                # Even layer entanglement:
                # 1. Ring of CNOT gates (nearest-neighbor entanglement)
                for i in range(self.n_qubits):
                    next_wire: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_wire])
                # 2. Additional long-range CNOTs connecting qubits separated by half the total qubit count
                half: int = self.n_qubits // 2
                for i in range(half):
                    qml.CNOT(wires=[i, i + half])
            else:
                # Odd layer entanglement:
                # 1. Ring of CZ gates (nearest-neighbor entanglement)
                for i in range(self.n_qubits):
                    next_wire: int = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, next_wire])
                # 2. Additional long-range CZ connections with separation of half the total qubit count
                half: int = self.n_qubits // 2
                for i in range(half):
                    qml.CZ(wires=[i, i + half])
