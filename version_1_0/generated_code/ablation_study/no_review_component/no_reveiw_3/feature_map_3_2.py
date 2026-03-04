import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualStageHadamardRedundantEncodingMap(BaseFeatureMap):
    """Dual-Stage Hadamard Redundant Encoding Map feature map.

    This feature map begins by applying Hadamard gates to all qubits to achieve an unbiased superposition state.
    The 80-dimensional input vector is partitioned into 10 disjoint blocks of 8 features each, assigning each qubit its
    unique block. For each qubit j (with j = 0,...,9), the block x[8*j:8*j+8] is encoded in two stages:
      Stage 1: Each feature is encoded with an RY rotation with angle π·x followed by an RZ rotation with angle (π/2)·x.
      Stage 2: The same features are re-encoded redundantly using RY rotations with angles (π/2)·x and RZ rotations with
               angles (π/3)·x.
    Following the encoding, a two-phase mixer entanglement layer is applied:
      Phase 1 (Mixer M1): Entangle adjacent qubits using CZ gates.
      Phase 2 (Mixer M2): Interleave connections between non-adjacent qubits (qubit q with q+2) using ControlledPhaseShift.

    Hyperparameters:
      mixer_nonadj_phase (float): Phase angle for non-adjacent entanglement in the mixer layer; default is π/8.
    """

    def __init__(
        self,
        n_qubits: int,
        mixer_nonadj_phase: float = np.pi / 8
    ) -> None:
        """Initialize the Dual-Stage Hadamard Redundant Encoding Map feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the target simulator).
            mixer_nonadj_phase (float, optional): Phase for non-adjacent entanglement in the mixer phase. Defaults to np.pi/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.mixer_nonadj_phase: float = mixer_nonadj_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Stage Hadamard Redundant Encoding Map.

        The circuit consists of the following steps:
          1. Apply Hadamard gates to all qubits to create an unbiased superposition.
          2. For each qubit, partition the 80-dimensional input into disjoint blocks of 8 features.
             a. Stage 1 Encoding: For each feature in the block, apply RY(π·x) followed by RZ((π/2)·x).
             b. Stage 2 Encoding: Re-encode the same features using RY((π/2)·x) followed by RZ((π/3)·x).
          3. Mixer Entanglement Layers:
             a. Mixer Phase 1: Entangle adjacent qubits using CZ gates.
             b. Mixer Phase 2: Entangle non-adjacent qubits (q and q+2) using ControlledPhaseShift gates.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        # Step 1: Apply Hadamard gate to all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Data encoding per qubit
        # Partition the 80-dimensional input into 10 disjoint blocks of 8 features each
        for q in range(self.n_qubits):
            start_index = 8 * q
            end_index = start_index + 8
            # Stage 1: Linear encoding
            for idx in range(start_index, end_index):
                value: float = x[idx]
                qml.RY(phi=np.pi * value, wires=[q])
                qml.RZ(phi=(np.pi / 2) * value, wires=[q])
            # Stage 2: Redundant alternative encoding
            for idx in range(start_index, end_index):
                value: float = x[idx]
                qml.RY(phi=(np.pi / 2) * value, wires=[q])
                qml.RZ(phi=(np.pi / 3) * value, wires=[q])

        # Step 3: Mixer entanglement layers
        # Mixer Phase 1: Entangle adjacent qubits using CZ gates
        for q in range(self.n_qubits - 1):
            qml.CZ(wires=[q, q + 1])

        # Mixer Phase 2: Entangle non-adjacent qubits (q and q+2) using ControlledPhaseShift gates
        for q in range(self.n_qubits):
            if q + 2 < self.n_qubits:
                qml.ControlledPhaseShift(phi=self.mixer_nonadj_phase, wires=[q, q + 2])
