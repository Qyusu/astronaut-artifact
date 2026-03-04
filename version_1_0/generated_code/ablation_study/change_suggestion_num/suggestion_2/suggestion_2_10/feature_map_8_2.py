import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Variable Periodicity with Intermediate Entanglement Map

    This feature map encodes an 80-dimensional PCA-reduced input onto a 10-qubit system using an overlapping sliding window mapping
    defined by: s(l, j) = (3*l + j) mod 80.
    For each layer l and qubit j:
      - The feature index is computed as (3*l + j) mod 80.
      - The corresponding feature value and its unnormalized PCA variance factor are used to compute rotation angles.
      - In even layers, a RX-RY rotation sequence is applied:
            R_y(angle = (s_beta * v * x) mod 2π) followed by R_x(angle = (s_alpha * v * x) mod 2π).
      - In odd layers, a RX-RZ rotation sequence is applied:
            R_z(angle = (s_gamma * v * x) mod 2π) followed by R_x(angle = (s_alpha * v * x) mod 2π).

    Following the rotations, an entanglement block U_ent^(l) is applied according to the following adaptive schedule:
      - If l mod 5 == 0: Full all-to-all entanglement (using CNOT between every pair of qubits).
      - If l mod 5 == 3: An intermediate entanglement pattern is used. A critical subgroup (by default, the first half of the qubits)
          is densely connected (all-to-all within the subgroup), and additionally a hub qubit from this subgroup is connected to all
          remaining qubits.
      - Otherwise: A composite entanglement block is applied consisting of:
            1. A nearest-neighbor ring (with periodic boundaries),
            2. Long-range connections (linking qubits separated by n_qubits//2), and
            3. Star connectivity with a hub chosen as (l mod n_qubits).
    """

    def __init__(self,
                 n_qubits: int,
                 s_alpha: float = 1.0,
                 s_beta: float = 1.0,
                 s_gamma: float = 1.0,
                 num_layers: int = 10,
                 variance_factors: np.ndarray = None) -> None:
        """Initialize the Variable Periodicity with Intermediate Entanglement Map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input mapping).
            s_alpha (float, optional): Scaling constant for the RX rotation. Defaults to 1.0.
            s_beta (float, optional): Scaling constant for the RY rotation in even layers. Defaults to 1.0.
            s_gamma (float, optional): Scaling constant for the RZ rotation in odd layers. Defaults to 1.0.
            num_layers (int, optional): Total number of layers in the circuit. Defaults to 10.
            variance_factors (np.ndarray, optional): An 80-dimensional array of unnormalized PCA variance factors.
                                                     If not provided, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.s_alpha: float = s_alpha
        self.s_beta: float = s_beta
        self.s_gamma: float = s_gamma
        self.num_layers: int = num_layers
        self.input_dim: int = 80  # Fixed input dimensionality

        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Variable Periodicity with Intermediate Entanglement Map.

        The circuit applies a sequence of L layers. In each layer l (0 <= l < num_layers) and for each qubit j (0 <= j < n_qubits):
          - Compute the feature index: feature_idx = (3*l + j) mod 80.
          - For even layers (l even): apply R_y followed by R_x rotations with angles computed as:
                R_y(phi = (s_beta * v * x) mod 2π) and R_x(phi = (s_alpha * v * x) mod 2π).
          - For odd layers (l odd): apply R_z followed by R_x rotations with angles computed as:
                R_z(phi = (s_gamma * v * x) mod 2π) and R_x(phi = (s_alpha * v * x) mod 2π).

        After data encoding in each layer, an adaptive entanglement block U_ent^(l) is applied:
          - If l mod 5 == 0: Apply full all-to-all entanglement via CNOT gates between every pair of qubits.
          - If l mod 5 == 3: Apply an intermediate entanglement pattern by densely connecting a critical subgroup of qubits.
            The default critical subgroup consists of the first half of the qubits. Additionally, a hub qubit from this subgroup
            is connected to all remaining qubits.
          - Otherwise: Apply a composite entanglement block consisting of a ring, long-range, and star connectivity.

        Args:
            x (np.ndarray): An 80-dimensional input data vector (PCA-reduced features).
        """
        for layer in range(self.num_layers):
            # Data encoding: apply rotations based on sliding window mapping s(l, j) = (3*l + j) mod 80
            for j in range(self.n_qubits):
                feature_idx: int = (3 * layer + j) % self.input_dim
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]

                if layer % 2 == 0:
                    # Even layer: apply RY then RX
                    angle_ry: float = (self.s_beta * variance * feature_value) % (2 * np.pi)
                    qml.RY(phi=angle_ry, wires=[j])
                    angle_rx: float = (self.s_alpha * variance * feature_value) % (2 * np.pi)
                    qml.RX(phi=angle_rx, wires=[j])
                else:
                    # Odd layer: apply RZ then RX
                    angle_rz: float = (self.s_gamma * variance * feature_value) % (2 * np.pi)
                    qml.RZ(phi=angle_rz, wires=[j])
                    angle_rx: float = (self.s_alpha * variance * feature_value) % (2 * np.pi)
                    qml.RX(phi=angle_rx, wires=[j])

            # Entanglement block for the current layer
            if layer % 5 == 0:
                # Full all-to-all entanglement: apply CNOT between every pair of qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            elif layer % 5 == 3:
                # Intermediate entanglement pattern
                # Define critical subgroup (e.g., first half of the qubits)
                critical_subgroup = list(range(self.n_qubits // 2))  # e.g., [0, 1, 2, 3, 4] for 10 qubits
                # Densely connect the critical subgroup (all-to-all within subgroup)
                for i in range(len(critical_subgroup)):
                    for j in range(i + 1, len(critical_subgroup)):
                        qml.CNOT(wires=[critical_subgroup[i], critical_subgroup[j]])
                # Additionally, connect a hub from the critical subgroup to all other qubits
                hub = critical_subgroup[0]
                for i in range(self.n_qubits):
                    if i not in critical_subgroup:
                        qml.CNOT(wires=[hub, i])
            else:
                # Composite entanglement block: ring, long-range, and star connectivity
                # 1. Nearest-neighbor ring (with periodic boundaries)
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])

                # 2. Long-range connections: connect qubits separated by n_qubits//2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = i + half
                    qml.CNOT(wires=[i, target])

                # 3. Star connectivity: choose a hub as (layer mod n_qubits) and connect it to all other qubits
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
