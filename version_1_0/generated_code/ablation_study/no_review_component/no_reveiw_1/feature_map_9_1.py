import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedAdaptiveTripleAxisBlockReuploadingWithTunedGlobalEntanglement(BaseFeatureMap):
    """Optimized Adaptive Triple-Axis Block Reuploading with Tuned Global Entanglement feature map.

    This feature map divides an 80-dimensional PCA-reduced input into 10 qubit blocks (each containing 8 features).
    For each qubit, the encoding is performed in three sequential stages:
      1. Stage 1: Encode features 1–3 using R_z rotations (angle = 2π·feature), then apply a lightweight global entanglement
         layer (U_GE1) implemented as a ring of ControlledPhaseShift gates connecting adjacent qubits.
      2. Stage 2: Encode features 4–6 using R_x rotations, followed by another global entanglement layer (U_GE2), again implemented
         as a ring of ControlledPhaseShift gates.
      3. Stage 3: Encode features 7–8 using R_y rotations.
    After these three stages, a reuploading stage applies R_z rotations over the entire block (all 8 features) to reinforce the
    encoded data. Finally, a tuned all-to-all global entanglement operator (U_GE3) is applied using ControlledPhaseShift gates
    between every pair of qubits to maximize cross-qubit phase interference.

    The overall unitary transformation is structured as:

      U_GE3 · [ ( ⨂_q R_z^(q,final)(x) ) · U_GE2 · ( ⨂_q R_x^(q)(x_{4-6}) ) · U_GE1 · ( ⨂_q ( R_z^(q)(x_{1-3}) R_y^(q)(x_{7-8}) ) ) ]

    where for a given qubit q (with block starting at index 8*q):
      R_z^(q)(x_{1-3}) = ∏_{i∈{0,1,2}} R_z(2π·x[8*q + i])
      R_x^(q)(x_{4-6}) = ∏_{i∈{3,4,5}} R_x(2π·x[8*q + i])
      R_y^(q)(x_{7-8}) = ∏_{i∈{6,7}} R_y(2π·x[8*q + i])
      R_z^(q,final)(x) = ∏_{i=0}^{7} R_z(2π·x[8*q + i])

    The quantum kernel is computed as K(x,x') = |⟨0|U†(x')U(x)|0⟩|².
    """
    def __init__(self, n_qubits: int = 10, lam: float = 1.0, 
                 ent_phase1: float = np.pi/4, 
                 ent_phase2: float = np.pi/6, 
                 ent_phase3: float = np.pi/3) -> None:
        """Initialize the Optimized Adaptive Triple-Axis Block Reuploading with Tuned Global Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input divided into 10 blocks, default is 10.
            lam (float, optional): Scaling factor for the rotation angles, default is 1.0.
            ent_phase1 (float, optional): Phase for U_GE1 (lightweight global entanglement layer), default is π/4.
            ent_phase2 (float, optional): Phase for U_GE2 (global entanglement layer after R_x rotations), default is π/6.
            ent_phase3 (float, optional): Phase for U_GE3 (tuned all-to-all global entanglement layer), default is π/3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lam: float = lam
        self.ent_phase1: float = ent_phase1
        self.ent_phase2: float = ent_phase2
        self.ent_phase3: float = ent_phase3
        self.block_size: int = 8  # 8 features per qubit block
        self.total_features: int = self.n_qubits * self.block_size  

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Adaptive Triple-Axis Block Reuploading with Tuned Global Entanglement feature map.

        The circuit is built in the following steps:
          1. Stage 1: For each qubit, apply R_z rotations using features 1–3 (indices 0,1,2).
          2. U_GE1: Apply a lightweight global entanglement layer using a ring of ControlledPhaseShift gates between adjacent qubits.
          3. Stage 2: For each qubit, apply R_x rotations using features 4–6 (indices 3,4,5).
          4. U_GE2: Apply a global entanglement layer using a ring of ControlledPhaseShift gates between adjacent qubits.
          5. Stage 3: For each qubit, apply R_y rotations using features 7–8 (indices 6,7).
          6. Reuploading Stage: For each qubit, re-upload the full block by applying R_z rotations using all 8 features (indices 0–7).
          7. U_GE3: Apply a tuned all-to-all global entanglement layer using ControlledPhaseShift gates between every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Stage 1: Encode features 1-3 using R_z rotations
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in [0, 1, 2]:
                angle = two_pi * self.lam * x[start + i]
                qml.RZ(phi=angle, wires=[q])

        # U_GE1: Lightweight global entanglement - ring structure using ControlledPhaseShift gates
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.ent_phase1, wires=[q, target])

        # Stage 2: Encode features 4-6 using R_x rotations
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in [3, 4, 5]:
                angle = two_pi * self.lam * x[start + i]
                qml.RX(phi=angle, wires=[q])

        # U_GE2: Global entanglement after R_x rotations - ring structure
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.ent_phase2, wires=[q, target])

        # Stage 3: Encode features 7-8 using R_y rotations
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in [6, 7]:
                angle = two_pi * self.lam * x[start + i]
                qml.RY(phi=angle, wires=[q])

        # Reuploading Stage: Re-encode the full block with R_z rotations over all 8 features
        for q in range(self.n_qubits):
            start = q * self.block_size
            for i in range(self.block_size):
                angle = two_pi * self.lam * x[start + i]
                qml.RZ(phi=angle, wires=[q])

        # U_GE3: Tuned all-to-all global entanglement - apply ControlledPhaseShift between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.ent_phase3, wires=[i, j])
