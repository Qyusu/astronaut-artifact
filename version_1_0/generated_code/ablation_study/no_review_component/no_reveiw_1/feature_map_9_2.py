import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualChannelSynchronizedBlockReuploadingWithCrossQubitFusion(BaseFeatureMap):
    """Dual-Channel Synchronized Block Reuploading with Cross-Qubit Fusion feature map.

    This feature map divides an 80-dimensional classical input into 10 blocks of 8 features (one block per qubit).
    Qubits are segregated into two channels based on their index parity:
      - For odd-indexed qubits (q % 2 == 1):
          * Encode features 1–4 using fixed-angle Rₓ rotations (angle = 2π·feature).
          * Encode features 5–8 using R_y rotations (angle = 2π·feature).
      - For even-indexed qubits (q % 2 == 0):
          * Encode features 1–4 using R_z rotations (angle = 2π·feature).
          * Encode features 5–8 using Rₓ rotations (angle = 2π·feature).

    After the individual encoding, a cross-qubit fusion layer couples each paired even and odd qubit via a CNOT gate
    (with the odd qubit acting as control and the even qubit as target). Optional fixed phase-correction rotations
    (using R_z) are applied immediately following the fusion gate to enhance noise resilience.

    Finally, an all-to-all global entanglement layer is implemented using controlled‑Z (CZ) gates between every
    pair of qubits. The full quantum kernel is given by:

      K(x,x') = |⟨0| U†(x') U(x) |0⟩|²

    where U(x) is the composite unitary defined by the above operations.
    """
    def __init__(self, n_qubits: int = 10, lam: float = 1.0, phase_corr: float = np.pi/8, apply_phase_correction: bool = True) -> None:
        """Initialize the Dual-Channel Synchronized Block Reuploading with Cross-Qubit Fusion feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. For an 80-dimensional input divided into 10 blocks, default is 10.
            lam (float, optional): Scaling factor for the rotation angles. Defaults to 1.0.
            phase_corr (float, optional): Fixed phase correction angle for optional phase-correction rotations. Defaults to π/8.
            apply_phase_correction (bool, optional): Flag to include phase-correction rotations after the fusion layer. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lam: float = lam
        self.phase_corr: float = phase_corr
        self.apply_phase_correction: bool = apply_phase_correction
        self.block_size: int = 8  # Each qubit block corresponds to 8 features
        self.total_features: int = self.n_qubits * self.block_size

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Channel Synchronized Block Reuploading with Cross-Qubit Fusion feature map.
        
        The circuit performs the following steps:
          1. Individual Encoding:
             - For each qubit block, if the qubit index is odd, encode features 1–4 with Rₓ rotations and features 5–8 with R_y rotations.
             - For even-indexed qubits, encode features 1–4 with R_z rotations and features 5–8 with Rₓ rotations.
          2. Cross-Qubit Fusion Layer:
             - Pair adjacent qubits (e.g., qubits 0 & 1, 2 & 3, etc.) using a CNOT gate with the odd qubit as control and the even qubit as target.
             - Optionally, apply fixed phase-correction R_z rotations on both qubits in the pair.
          3. Global Entanglement:
             - Apply controlled‑Z (CZ) gates between every pair of qubits to entangle the entire register.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be {self.total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Step 1: Individual Encoding for each qubit block
        for q in range(self.n_qubits):
            start = q * self.block_size
            # Odd-indexed qubits: use Rₓ for features 1-4 and R_y for features 5-8
            if q % 2 == 1:
                # Encode features 1–4 with Rₓ rotations
                for i in range(0, 4):
                    angle = two_pi * self.lam * x[start + i]
                    qml.RX(phi=angle, wires=[q])
                
                # Encode features 5–8 with R_y rotations
                for i in range(4, 8):
                    angle = two_pi * self.lam * x[start + i]
                    qml.RY(phi=angle, wires=[q])
            else:
                # Even-indexed qubits: use R_z for features 1-4 and Rₓ for features 5-8
                for i in range(0, 4):
                    angle = two_pi * self.lam * x[start + i]
                    qml.RZ(phi=angle, wires=[q])
                
                for i in range(4, 8):
                    angle = two_pi * self.lam * x[start + i]
                    qml.RX(phi=angle, wires=[q])
        
        # Step 2: Cross-Qubit Fusion Layer
        # Pair qubits as (0,1), (2,3), (4,5), (6,7), (8,9)
        for i in range(0, self.n_qubits, 2):
            if i + 1 < self.n_qubits:
                # Use CNOT with the odd qubit as control and the even qubit as target
                qml.CNOT(wires=[i + 1, i])
                
                # Optional phase-correction rotations after the fusion gate
                if self.apply_phase_correction:
                    qml.RZ(phi=self.phase_corr, wires=[i])
                    qml.RZ(phi=self.phase_corr, wires=[i + 1])
        
        # Step 3: Global Entanglement Layer
        # Apply controlled‑Z gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Note: In practice, disjoint sets of these gates could be scheduled in parallel to reduce circuit depth on NISQ devices.
