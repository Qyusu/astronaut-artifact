import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class GlobalNormalizationFeatureMap(BaseFeatureMap):
    """
    Global Normalization with 0.95π Scaling and f_noise-Activated Local Links feature map.

    This feature map implements the following design steps:
      1. Input Permutation:
         The 80-dimensional input feature vector is permuted using the cyclic rule P(i) = (i+3) mod 80.
         This redistributes the high-variance features evenly across the 10-qubit register.

      2. Redundant Encoding:
         Each of the 80 features is redundantly encoded on two qubits using the mappings:
            - i mod 10
            - (i+1) mod 10
         This helps safeguard the original data representation under noisy conditions.

      3. Variance-Aware Rotations:
         A rotation schedule is applied based on feature index:
            - For features 1–25 (i.e. indices 0 to 24): a fixed RX rotation is used.
            - For features 26–80 (i.e. indices 25 to 79): a cyclic sequence of rotations (RX, RY, RZ) is applied.
         The rotation angles are scaled by 0.95π multiplied by the corresponding permuted feature value.

      4. Local Entanglement:
         A dual-layer local entanglement is established for each qubit q by applying:
            - A ring link: CZ between qubit q and (q+1) mod 10 (always applied).
            - Additional short-range links: 
                  • A controlled phase shift gate (with phase = f_noise·π) between qubit q and (q+2) mod 10.
                  • A controlled phase shift gate (with phase = f_noise·π) between qubit q and (q+5) mod 10.
         The f_noise parameter modulates the strength of these additional links.

      5. Global Entanglement:
         A complete graph of CZ gates is applied across all qubits to establish global entanglement.

    Note: An optional normalization factor (N) is indicated in the design but is omitted here as it does not alter measurement probabilities.
    Although the design is independent of the number of qubits, this implementation will be executed on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int, rotation_scale: float = 0.95 * np.pi, f_noise: float = 0.5) -> None:
        """
        Initialize the Global Normalization feature map.

        Args:
            n_qubits (int): Number of qubits. This design is primarily intended for a 10-qubit system.
            rotation_scale (float, optional): Scaling factor for the rotation angles. Default is 0.95·π.
            f_noise (float, optional): Noise modulation factor for additional local links. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.f_noise: float = f_noise
        self.n_features: int = 80

        # Define the cyclic permutation: P(i) = (i+3) mod 80
        self.permutation = np.array([(i + 3) % self.n_features for i in range(self.n_features)])

        # Build a mapping from qubits to the list of feature indices redundantly encoded on them.
        # Each feature i is encoded on qubit (i mod n_qubits) and qubit ((i+1) mod n_qubits).
        self.qubit_features = {}
        for q in range(self.n_qubits):
            features_for_q = []
            for i in range(self.n_features):
                if (i % self.n_qubits == q) or (((i + 1) % self.n_qubits) == q):
                    features_for_q.append(i)
            features_for_q.sort()
            self.qubit_features[q] = features_for_q

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Global Normalization feature map.

        The circuit performs the following operations:
          1. Redundant Encoding with Variance-Aware Rotations:
             - The input features are first permuted using P(i) = (i+3) mod 80.
             - For each qubit, for every feature index i mapped to that qubit, a rotation is applied with angle = 0.95·π·x[P(i)].
             - For features 1–25 (indices 0 to 24): fixed RX rotation is applied.
             - For features 26–80 (indices 25 to 79): a cyclic sequence (RX, RY, RZ) is used, determined by (i-25) mod 3.

          2. f_noise-Activated Local Entanglement:
             - A ring connectivity is established by applying CZ between each qubit q and (q+1) mod n_qubits.
             - Additional local links are activated between qubit q and:
                  • (q+2) mod n_qubits
                  • (q+5) mod n_qubits
               These links use ControlledPhaseShift with phase = f_noise·π, modulating their entanglement strength.

          3. Global Entanglement:
             - A complete graph of CZ gates is applied across all qubits.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values in the range [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1: Redundant Encoding with Variance-Aware Rotations
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Permute the feature index according to P(i) = (i+3) mod 80
                permuted_index = self.permutation[feature_index]
                angle = self.rotation_scale * x[permuted_index]

                if feature_index < 25:
                    # For features 1-25: fixed RX rotation
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For features 26-80: apply cyclic rotations (RX, RY, RZ)
                    rotation_choice = (feature_index - 25) % 3
                    if rotation_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif rotation_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    else:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 2: f_noise-Activated Local Entanglement 
        for q in range(self.n_qubits):
            # Ring connectivity: link qubit q with its immediate neighbor (q+1) mod n_qubits
            neighbor = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, neighbor])
            
            # Additional short-range links modulated by f_noise
            neighbor_2 = (q + 2) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.f_noise * np.pi, wires=[q, neighbor_2])
            
            neighbor_5 = (q + 5) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.f_noise * np.pi, wires=[q, neighbor_5])

        # Stage 3: Global Entanglement
        # Apply CZ gates across every distinct pair of qubits to form a complete entanglement graph
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # Note: A fixed normalization factor (N) is indicated in the design but is omitted here
        # as it does not affect the outcome of the quantum measurement probabilities.
