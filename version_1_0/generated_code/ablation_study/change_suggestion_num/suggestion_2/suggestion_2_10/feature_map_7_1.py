import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Variance-Preserved Fixed Ordering Composite Map.

    This feature map encodes an 80-dimensional PCA-reduced feature vector onto a fixed number of qubits (e.g. 10) via an overlapping sliding window.
    The sliding window is defined by:
        s(l, j) = (3*l + j) mod 80
    ensuring multiple re-uploads of each feature without reordering qubits.

    The encoding is strictly linear and non-trainable:
      - In every layer, each qubit j is first rotated about the X axis via qml.RX with angle = α * v[s(l,j)] * x[s(l,j)],
      - For even layers, a subsequent qml.RY is applied with angle = β * v[s(l,j)] * x[s(l,j)],
      - For odd layers, a qml.RZ is applied with angle = γ * v[s(l,j)] * x[s(l,j)].
    Here, v represents the raw (unnormalized) PCA variance factors, thereby preserving the original dynamic range.

    After the data encoding in each layer, an entanglement block is executed:
      - If l mod 4 == 0, a full all-to-all entanglement is implemented using CNOT gates between every pair of qubits.
      - Otherwise, a composite entanglement block is used that includes a nearest-neighbor ring (with periodic boundary),
        long-range connections (qubits separated by n_qubits//2), and a star pattern where the hub is chosen as (l mod n_qubits).
    """

    def __init__(self,
                 n_qubits: int,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 num_layers: int = 10,
                 variance_factors: np.ndarray = None) -> None:
        """Initialize the Variance-Preserved Fixed Ordering Composite Map.

        Args:
            n_qubits (int): Number of qubits; for an 80-dimensional input, typically 10.
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation (applied in even layers). Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation (applied in odd layers). Defaults to 1.0.
            num_layers (int, optional): Total number of layers in the circuit. Defaults to 10.
            variance_factors (np.ndarray, optional): An 80-dimensional array of raw PCA variance factors. 
                                                     If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.num_layers: int = num_layers
        self.input_dim: int = 80

        # Set the PCA variance factors; use ones if not provided
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variance-Preserved Fixed Ordering Composite Map.

        For each layer l (ranging from 0 to num_layers-1) and each qubit j (ranging from 0 to n_qubits-1):
          - Compute the feature index as s(l,j) = (3*l + j) mod 80.
          - Retrieve x[s(l,j)] and its corresponding variance factor v = variance_factors[s(l,j)].
          - Apply the following rotations:
              * qml.RX with angle = α * v * x[s(l,j)] (applied on every layer),
              * For even layers (l even): qml.RY with angle = β * v * x[s(l,j)],
              * For odd layers (l odd): qml.RZ with angle = γ * v * x[s(l,j)].

        After encoding, apply an entanglement block:
          - If l mod 4 == 0: full all-to-all entanglement via CNOT gates among every pair of qubits.
          - Otherwise: composite entanglement block comprising:
              1. Nearest-neighbor ring (with periodic boundary conditions),
              2. Long-range connections (linking qubits separated by n_qubits//2), and
              3. Star topology with the hub set as (l mod n_qubits).

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        for layer in range(self.num_layers):
            for j in range(self.n_qubits):
                # Calculate the sliding window index: s(l, j) = (3*layer + j) mod 80
                feature_idx: int = (3 * layer + j) % self.input_dim

                # Retrieve the feature value and its corresponding raw PCA variance factor
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                # Apply RX rotation: angle = alpha * variance * feature_value
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=[j])

                # Apply secondary rotation based on layer parity
                if layer % 2 == 0:
                    # Even layer: apply RY rotation with angle = beta * variance * feature_value
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=[j])
                else:
                    # Odd layer: apply RZ rotation with angle = gamma * variance * feature_value
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[j])

            # Apply the entanglement block after encoding each layer
            if layer % 4 == 0:
                # Full all-to-all entanglement: apply a CNOT gate between every unique pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring (with periodic boundary conditions)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])

                # 2. Long-range connections: connect qubits separated by n_qubits // 2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = i + half
                    qml.CNOT(wires=[i, target])

                # 3. Star entanglement: choose a hub qubit (based on the current layer index) and connect it to all other qubits
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
