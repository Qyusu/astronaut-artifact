import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalMultiStageBlockInterleavingFeatureMap(BaseFeatureMap):
    """Hierarchical Multi-Stage Block Interleaving Feature Map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 blocks (one per qubit),
    where each block contains 8 features. Each block is split into three segments:
      - S1: the first 3 features
      - S2: the next 3 features
      - S3: the final 2 features
    For each segment the qubit undergoes Rz rotations with rotation angles computed as 2π times
    a segment-specific scaling factor (s₁, s₂, or s₃) and the normalized feature value.
    Between these rotation stages, fixed entanglement operators are applied. 

    The circuit structure is as follows:
      1. For each qubit, apply Rz rotations for segment S1 using features {1,2,3}.
      2. Apply a fixed entanglement operator U_E^(0) (a ring of CNOTs) across all qubits.
      3. For each qubit, apply Rz rotations for segment S2 using features {4,5,6}.
      4. Apply a second fixed entanglement operator U_E^(1) (a ring of CNOTs) across all qubits.
      5. For each qubit, apply Rz rotations for segment S3 using features {7,8}.
      6. Finally, apply a global entanglement operator U_E^(2) (an all-to-all pattern of controlled-phase gates)
         to mix information across all qubits.

    The overall unitary is given by:
      U(x) = U_E^(2) [ \otimes_(q=1)^(10) ( R_S3^(q)(x) U_E^(1) R_S2^(q)(x) U_E^(0) R_S1^(q)(x) ) ]
    where
      R_Sk^(q)(x) = \prod_(i \in S_k) R_z(2π s_k x_{8q + i}), with
      S1 = {0, 1, 2}, S2 = {3, 4, 5}, S3 = {6, 7} (using zero-indexing for the feature positions).

    Note: All rotations are non-trainable and are applied with fixed scaling factors.
    """

    def __init__(self, n_qubits: int = 10, s1: float = 1.0, s2: float = 1.0, s3: float = 1.0, global_phase: float = np.pi/4) -> None:
        """Initialize the Hierarchical Multi-Stage Block Interleaving Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits (blocks). Default is 10.
            s1 (float, optional): Scaling factor for the first segment (features 1-3). Default is 1.0.
            s2 (float, optional): Scaling factor for the second segment (features 4-6). Default is 1.0.
            s3 (float, optional): Scaling factor for the third segment (features 7-8). Default is 1.0.
            global_phase (float, optional): Phase angle for the global entanglement operator U_E^(2).
                                            Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.s1: float = s1
        self.s2: float = s2
        self.s3: float = s3
        self.global_phase: float = global_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Multi-Stage Block Interleaving Feature Map.

        The 80-dimensional input is partitioned into 10 blocks (each of 8 features). For each qubit (block):
          1. Apply Rz rotations for segment S1 (first 3 features) using scaling factor s1.
          2. Apply a fixed entanglement operator U_E^(0) (ring of CNOTs across all qubits).
          3. Apply Rz rotations for segment S2 (next 3 features) using scaling factor s2.
          4. Apply a second fixed entanglement operator U_E^(1) (ring of CNOTs across all qubits).
          5. Apply Rz rotations for segment S3 (final 2 features) using scaling factor s3.
          6. Finally, apply a global entanglement operator U_E^(2) via an all-to-all pattern of
             controlled-phase gates.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * 8,), i.e. 80-dimensional (normalized in [0, 1]).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data must be {expected_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Step 1: Apply Rz rotations for segment S1 for each qubit (first 3 features per block)
        for q in range(self.n_qubits):
            block_start = q * 8
            for i in range(3):  # indices 0,1,2 for S1
                angle = two_pi * self.s1 * x[block_start + i]
                qml.RZ(phi=angle, wires=q)

        # Step 2: Apply first entanglement operator U_E^(0) (ring of CNOT gates across qubits)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 3: Apply Rz rotations for segment S2 for each qubit (next 3 features per block)
        for q in range(self.n_qubits):
            block_start = q * 8
            for i in range(3, 6):  # indices 3,4,5 for S2
                angle = two_pi * self.s2 * x[block_start + i]
                qml.RZ(phi=angle, wires=q)

        # Step 4: Apply second entanglement operator U_E^(1) (ring of CNOT gates across qubits)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 5: Apply Rz rotations for segment S3 for each qubit (final 2 features per block)
        for q in range(self.n_qubits):
            block_start = q * 8
            for i in range(6, 8):  # indices 6,7 for S3
                angle = two_pi * self.s3 * x[block_start + i]
                qml.RZ(phi=angle, wires=q)

        # Step 6: Apply global entanglement operator U_E^(2) via an all-to-all pattern of controlled-phase gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, j])
