import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class HybridRingOffsetEntanglementFeatureMap(BaseFeatureMap):
    """
    Hybrid Ring-Offset Entanglement with 0.93π Scaling feature map.

    This feature map performs the following steps:
      1. Permutation: The 80-dimensional input is cyclically permuted with the mapping
         P(i) = (i + 3) mod 80 to uniformly redistribute high-variance features.
      2. Redundant encoding: Each feature is encoded onto two qubits using the mappings
         (i mod 10) and ((i + 1) mod 10), ensuring complete information retention.
      3. Variance-aware rotation encoding:
         - For feature indices 0 to 24 (top 25 features), a fixed RX rotation is applied.
         - For feature indices 25 to 79, rotations are applied in a cyclic pattern among RX, RY,
           and RZ, with a linear scaling of 0.93·π times the corresponding permuted feature value.
      4. Two-tier entanglement:
         - Local entanglement: 
             * A ring topology is formed by applying CZ gates between adjacent qubits
               (i.e. between qubit q and (q+1) mod 10).
             * An offset entanglement is established by applying CZ gates between qubits
               q and ((q+5) mod 10).
         - Global entanglement: A complete graph of CZ gates is applied between every pair of
           distinct qubits to capture long-range correlations.
      5. Optional normalization factor (N): A fixed normalization factor (assumed to have unit
         magnitude) is applied via a diagonal unitary operation to counteract amplitude attenuation.

    Note:
      - While this design is independent of the number of qubits, it is intended to run on a
        10-qubit simulator.
      - No measurement operations are included in the circuit.
    """

    def __init__(self, n_qubits: int, rotation_scale: float = 0.93 * np.pi, norm_factor: complex = 1.0) -> None:
        """
        Initialize the Hybrid Ring-Offset Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The design is intended for a 10-qubit system.
            rotation_scale (float, optional): Scaling factor for rotation angles. Default is 0.93·π.
            norm_factor (complex, optional): Optional fixed normalization factor (assumed to have unit magnitude). Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.rotation_scale: float = rotation_scale
        self.norm_factor: complex = norm_factor
        self.n_features: int = 80

        # Define the cyclic permutation: P(i) = (i + 3) mod 80
        self.permutation = np.array([(i + 3) % self.n_features for i in range(self.n_features)])

        # Create a mapping from each qubit to the feature indices that will be encoded onto it.
        # Each feature i is redundantly encoded on qubit (i mod n_qubits) and qubit ((i+1) mod n_qubits).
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
        Construct the quantum circuit for the Hybrid Ring-Offset Entanglement feature map.

        The circuit performs the following operations:
          1. Redundant encoding with variance-aware rotations:
             - The input x is first permuted using P(i) = (i+3) mod 80.
             - For each qubit q, for every feature index i that maps to q (i mod 10 == q or (i+1) mod 10 == q),
               the rotation angle is computed as 0.93·π·x[P(i)].
             - For i in [0, 24], RX is applied. For i in [25, 79], rotations cycle among RX, RY, and RZ.
          2. Local entanglement:
             - A ring topology is established: CZ is applied between each qubit q and its neighbor (q+1 mod 10).
             - Offset entanglement: CZ is applied between qubit q and qubit ((q+5) mod 10).
          3. Global entanglement:
             - CZ gates are applied between every pair of distinct qubits (complete graph).
          4. Optional normalization:
             - If the normalization factor (N) is not 1, a diagonal unitary is applied to scale the state.

        Args:
            x (np.ndarray): 80-dimensional input vector with values in [0, 1].
        """
        if x.shape[0] != self.n_features:
            raise ValueError(f"Expected input dimension {self.n_features}, but got {x.shape[0]}")

        # Stage 1: Redundant encoding with variance-aware rotations using the permuted features
        for q in range(self.n_qubits):
            for feature_index in self.qubit_features[q]:
                # Apply the cyclic permutation: use permuted feature index
                permuted_index = self.permutation[feature_index]
                angle = self.rotation_scale * x[permuted_index]

                if feature_index < 25:
                    # Top 25 features: fixed RX rotation
                    qml.RX(phi=angle, wires=[q])
                else:
                    # For remaining features, use a cyclic sequence among RX, RY, and RZ
                    axis_choice = (feature_index - 25) % 3
                    if axis_choice == 0:
                        qml.RX(phi=angle, wires=[q])
                    elif axis_choice == 1:
                        qml.RY(phi=angle, wires=[q])
                    elif axis_choice == 2:
                        qml.RZ(phi=angle, wires=[q])

        # Stage 2: Local entanglement
        # Ring topology: connect each qubit with its adjacent qubit
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])
        # Offset entanglement: connect each qubit with the qubit 5 positions ahead
        for q in range(self.n_qubits):
            offset_q = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, offset_q])

        # Stage 3: Global entanglement - apply CZ gates between every distinct pair of qubits
        for control in range(self.n_qubits):
            for target in range(control + 1, self.n_qubits):
                qml.CZ(wires=[control, target])

        # Stage 4: Optional normalization via a diagonal unitary (applied globally) if norm_factor is not 1
        if self.norm_factor != 1.0:
            dim = 2 ** self.n_qubits
            diag_unitary = np.array([self.norm_factor] * dim, dtype=complex)
            qml.DiagonalQubitUnitary(D=diag_unitary, wires=list(range(self.n_qubits)))

        # The quantum circuit is constructed with hybrid rotation encoding, followed by a two-tier entanglement strategy.