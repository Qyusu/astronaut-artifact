import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalMultiStageSubblockReuploadingWithCascadeGlobalEntanglement(BaseFeatureMap):
    """Hierarchical Multi-Stage Subblock Reuploading with Cascade Global Entanglement feature map.

    This feature map divides an 80-dimensional PCA-reduced data vector into 10 blocks (one block per qubit),
    with each block containing 8 features. Each block is segmented into subregions that are encoded sequentially:

      1. Subregion 1 (features 1–2): Encoded using Rz rotations (angle = 2π * lam * feature).
      2. Local Entanglement (U_LE): A ring of CNOT gates entangles neighboring qubits.
      3. Subregion 2 (features 3–4): Encoded using Rx rotations.
      4. Local Entanglement (U_LE): A second ring of CNOT gates is applied.
      5. Subregion 3 (features 5–6): Encoded using Ry rotations.
      6. Full Block Reuploading (features 1–8): Encoded using Rz rotations over all 8 features in the block.
      7. Global Entanglement (U_global): A cascade of a controlled-phase network (U_CP) followed by an all-to-all controlled-Z network (U_CZ) entangles all qubits.

    The overall kernel is defined as:
      K(x,x') = |⟨0| U_global [⊗_{q=1}^{10} (U_Rz^(q,sub1) • U_LE^(q) • U_Rx^(q,sub2) • U_LE^(q) • U_Ry^(q,sub3) • U_Rz^(q,full))] |0⟩|^2
    where the rotations are performed with angles given by 2π * lam * feature_value.
    An optional scaling parameter (lam) is introduced to adjust phase sensitivities.
    """
    def __init__(self, n_qubits: int = 10, lam: float = 1.0, cp_angle: float = np.pi/4) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            lam (float, optional): Scaling factor for rotation angles. Default is 1.0.
            cp_angle (float, optional): Fixed angle for the controlled-phase network. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lam: float = lam
        self.cp_angle: float = cp_angle
        self.block_size: int = 8  # Each qubit is assigned 8 features
        self.total_features: int = self.n_qubits * self.block_size

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Multi-Stage Subblock Reuploading with Cascade Global Entanglement feature map.

        The circuit follows these stages:
          1. Subregion 1 Encoding: For each qubit block, encode features 1–2 using Rz rotations.
          2. Local Entanglement: Apply a ring of CNOT gates across all qubits.
          3. Subregion 2 Encoding: For each qubit block, encode features 3–4 using Rx rotations.
          4. Local Entanglement: Apply a second ring of CNOT gates across all qubits.
          5. Subregion 3 Encoding: For each qubit block, encode features 5–6 using Ry rotations.
          6. Full Block Reuploading: For each qubit block, reupload all features (1–8) using Rz rotations.
          7. Global Entanglement: First, apply a controlled-phase network (ring of ControlledPhaseShift gates), then an all-to-all CZ network.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Stage 1: Subregion 1 Encoding (features 1-2 -> indices 0,1) using Rz rotations
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in range(0, 2):
                angle = two_pi * self.lam * x[start + i]
                qml.RZ(phi=angle, wires=[q])

        # Local Entanglement 1: Ring of CNOT gates across qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        # Closing the ring
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Stage 2: Subregion 2 Encoding (features 3-4 -> indices 2,3) using Rx rotations
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in range(2, 4):
                angle = two_pi * self.lam * x[start + i]
                qml.RX(phi=angle, wires=[q])

        # Local Entanglement 2: Second ring of CNOT gates across qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Stage 3: Subregion 3 Encoding (features 5-6 -> indices 4,5) using Ry rotations
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in range(4, 6):
                angle = two_pi * self.lam * x[start + i]
                qml.RY(phi=angle, wires=[q])

        # Stage 4: Full Block Reuploading using Rz rotations over all 8 features (indices 0-7)
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in range(0, 8):
                angle = two_pi * self.lam * x[start + i]
                qml.RZ(phi=angle, wires=[q])

        # Global Entanglement:
        # U_CP: Controlled-phase network as a ring of ControlledPhaseShift gates
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.cp_angle, wires=[q, next_q])

        # U_CZ: All-to-all controlled-Z network
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
