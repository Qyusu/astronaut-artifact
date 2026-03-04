import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleStageReuploadingLayeredGlobalAggregationFeatureMap(BaseFeatureMap):
    """Triple-Stage Reuploading with Layered Global Aggregation Feature Map.

    This feature map divides an 80-dimensional PCA-reduced input into 10 blocks (each containing 8 features),
    with each block mapped to a separate qubit. The circuit is constructed as follows:

      1. U_Rz(x): For each qubit, apply a series of R_z rotations. Each qubit undergoes 8 R_z rotations with
         angles computed as 2π times the corresponding feature value, encoding the full feature block.
      2. U_E1: An intermediate entanglement layer implemented as a ring of CNOT gates that couples adjacent qubits.
      3. U_Rx(x): A reuploading layer that applies 8 R_x rotations per qubit using the same feature block.
      4. U_E2: A second entanglement stage using controlled-phase operations in a ring topology, further interconnecting the qubits.
      5. U_Ry(x): A third reuploading layer that applies 8 R_y rotations per qubit using the full feature block once more.
      6. U_global: A final global entanglement operator implementing an all-to-all network of controlled-phase gates
         to uniformly mix quantum states.
         
    The overall circuit implements the mapping:

      U_global · U_Ry(x) · U_E2 · U_Rx(x) · U_E1 · U_Rz(x)

    The quantum kernel is given by the squared magnitude of the overlap with the zero state.

    All rotation angles are scaled by 2π and an adjustable scaling factor 'lam'.
    """
    def __init__(self, n_qubits: int = 10, lam: float = 1.0, ent_phase1: float = np.pi/4, ent_phase2: float = np.pi/6) -> None:
        """Initialize the Triple-Stage Reuploading with Layered Global Aggregation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input partitioned into 10 blocks, use 10.
            lam (float, optional): Scaling factor for the rotation angles. Default is 1.0.
            ent_phase1 (float, optional): Fixed rotation angle for the intermediate controlled-phase entanglement (U_E2).
                                          Default is π/4.
            ent_phase2 (float, optional): Fixed rotation angle for the global all-to-all controlled-phase entanglement (U_global).
                                          Default is π/6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lam: float = lam
        self.ent_phase1: float = ent_phase1
        self.ent_phase2: float = ent_phase2
        self.block_size: int = 8  # Each block contains 8 features
        self.total_features: int = self.n_qubits * self.block_size  # Should be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Triple-Stage Reuploading with Layered Global Aggregation Feature Map.
        
        The circuit applies the following sequence of operations on the qubit register:
          1. U_Rz(x): For each qubit, apply R_z rotations encoding the block's features.
          2. U_E1: Apply a ring of CNOT gates, coupling adjacent qubits.
          3. U_Rx(x): Reupload the feature block using R_x rotations on each qubit.
          4. U_E2: Apply a ring of controlled-phase gates (with fixed angle) to further entangle the qubits.
          5. U_Ry(x): Reupload the feature block once more using R_y rotations on each qubit.
          6. U_global: Apply global all-to-all controlled-phase entanglement among all qubits.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # 1. U_Rz(x): First embedding with R_z rotations for each qubit
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in range(self.block_size):
                angle = two_pi * self.lam * x[start + i]
                qml.RZ(phi=angle, wires=[q])

        # 2. U_E1: Intermediate entanglement layer using a CNOT ring
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # 3. U_Rx(x): Reuploading the feature block with R_x rotations
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in range(self.block_size):
                angle = two_pi * self.lam * x[start + i]
                qml.RX(phi=angle, wires=[q])

        # 4. U_E2: Second entanglement stage using controlled-phase operations in a ring
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.ent_phase1, wires=[q, target])

        # 5. U_Ry(x): Third reuploading with R_y rotations
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in range(self.block_size):
                angle = two_pi * self.lam * x[start + i]
                qml.RY(phi=angle, wires=[q])

        # 6. U_global: Global all-to-all controlled-phase entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.ent_phase2, wires=[i, j])
