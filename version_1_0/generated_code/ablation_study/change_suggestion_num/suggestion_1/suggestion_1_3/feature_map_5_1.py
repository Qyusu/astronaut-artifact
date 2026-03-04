import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Unified Scaling Dual Alternating with Optimized Cross Entanglement Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced MNIST input into 10 segments of 8 features each,
    where each segment is encoded onto a dedicated qubit using fixed, non-trainable rotations with a unified scaling factor.
    
    The circuit consists of the following layers:
      1. First Encoding Layer:
         For each qubit, for every feature in its corresponding segment, apply:
           - R_y rotation with angle = (π/2)·x
           - R_z rotation with angle = (π/2)·x

      2. Ring Entanglement Layer (U_ring):
         Apply controlled-Z (CZ) gates between each qubit and its adjacent neighbor in a cyclic arrangement
         (i.e., qubit j with qubit (j+1) mod n_qubits).

      3. Second Encoding Layer:
         For each qubit, for every feature in its segment, apply the rotations in reversed order:
           - R_z rotation with angle = (π/2)·x
           - R_y rotation with angle = (π/2)·x

      4. Cross Entanglement Layer (U_cross):
         For qubits on opposite ends of the register, apply CZ gates between qubit j and qubit j+n_qubits/2 for
         j = 0,..., (n_qubits/2 - 1), capturing long-range, global correlations.

    The overall mapping implemented on the initial state |0⟩^(⊗ n_qubits) is given by:

      Φ(x) = U_cross [ ⊗_{j=1}^{10} ∏_{k=1}^{8} R_z((π/2)·x_{8(j-1)+k}) R_y((π/2)·x_{8(j-1)+k}) ]
             U_ring  [ ⊗_{j=1}^{10} ∏_{k=1}^{8} R_y((π/2)·x_{8(j-1)+k}) R_z((π/2)·x_{8(j-1)+k}) ] |0⟩^(⊗10).
    
    Note:
      - The input vector x is assumed to have a length divisible by n_qubits. For an 80-dimensional input and 10 qubits,
        each qubit encodes 8 features.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi/2) -> None:
        """Initialize the Unified Scaling Dual Alternating with Optimized Cross Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            scale (float, optional): Scaling factor applied to the rotation angles. Defaults to π/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scale = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Unified Scaling Dual Alternating with Optimized Cross Entanglement feature map.

        The circuit performs the following operations sequentially:
          1. First Encoding Layer: For each qubit, encoding its assigned segment of features by applying
             R_y then R_z rotations with angles computed as (scale * feature), where scale = π/2.
          2. Ring Entanglement Layer (U_ring): Apply CZ gates between each qubit and its neighbor in a cyclic manner.
          3. Second Encoding Layer: For each qubit, apply rotations in reversed order (R_z then R_y) using the same scaling.
          4. Cross Entanglement Layer (U_cross): For qubit indices 0 to (n_qubits/2 - 1), apply CZ gates
             between qubit j and qubit j + n_qubits/2 to capture long-range correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = len(x)
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input length {total_features} is not divisible by number of qubits {self.n_qubits}.")
        segment_length = total_features // self.n_qubits

        # --- First Encoding Layer ---
        # Apply R_y then R_z rotations for each feature in the segment on each qubit.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RY(phi=self.scale * feature, wires=[qubit])
                qml.RZ(phi=self.scale * feature, wires=[qubit])

        # --- Ring Entanglement Layer (U_ring) ---
        # Apply CZ gates between each qubit and its neighbor (with cyclic wrap-around).
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])

        # --- Second Encoding Layer ---
        # Apply R_z then R_y rotations for each feature in the segment on each qubit.
        for qubit in range(self.n_qubits):
            segment = x[qubit * segment_length:(qubit + 1) * segment_length]
            for feature in segment:
                qml.RZ(phi=self.scale * feature, wires=[qubit])
                qml.RY(phi=self.scale * feature, wires=[qubit])

        # --- Cross Entanglement Layer (U_cross) ---
        # Connect qubits on opposite ends of the register: for qubits 0 to (n_qubits/2 - 1), apply CZ gates with qubit j+n_qubits/2.
        half = self.n_qubits // 2
        for j in range(half):
            qml.CZ(wires=[j, j + half])
