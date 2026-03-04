import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class StatisticallyCalibratedPhaseShiftedDoubleLayerWithHybridIntermediateEntanglement(BaseFeatureMap):
    """Statistically-Calibrated Phase-Shifted Double-Layer with Hybrid Intermediate Entanglement feature map.

    This feature map encodes an 80-dimensional input by dividing it into partitions, each mapped to a dedicated qubit.
    The encoding follows two layers of local rotations interleaved with a hybrid entanglement layer, and concludes with a
    ring entanglement layer.

    First Encoding Block:
      For each qubit and for every feature in its assigned partition, apply:
        - RZ with angle (pi/2) * x
        - RY with angle pi * x

    Intermediate Hybrid Entanglement Layer:
      For each qubit j, apply controlled-Z (CZ) gates with two different offsets:
        - One coupling with qubit (j + 5) mod n_qubits (diametrically opposed for 10-qubit case).
        - One coupling with qubit (j + 2) mod n_qubits (next-nearest neighbor).
      To avoid duplicate applications, each unique pair is only coupled once.

    Second Encoding Block:
      For each qubit and for every feature in its partition, apply:
        - RZ with angle (pi/2) * x
        - A fixed phase shift RZ with angle δ, where δ is computed as (median(x) * delta_scale).
        - RY with angle pi * x

    Final Entanglement Layer:
      A ring entanglement is established by connecting each qubit with its immediate neighbor via a CZ gate.

    The design assumes that the 80-dimensional input is divided evenly among the qubits (i.e., 80 % n_qubits == 0),
    and is intended to be used on a 10-qubit simulator, though it is made independent of the actual number of qubits.
    
    Hyperparameters:
      delta_scale (float): Scaling factor for the fixed phase shift δ. Default is pi/4.
    """

    def __init__(self, n_qubits: int, delta_scale: float = np.pi/4) -> None:
        """Initialize the Statistically-Calibrated Phase-Shifted Double-Layer with Hybrid Intermediate Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input will be divided equally among these qubits.
            delta_scale (float, optional): Scaling factor for the fixed phase shift δ. Default is pi/4.

        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits
        self.delta_scale: float = delta_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Statistically-Calibrated Phase-Shifted Double-Layer with Hybrid Intermediate Entanglement feature map.

        The circuit consists of the following stages:
          1. First Encoding Block (Local Encoding):
             For each qubit, for every feature in its assigned partition, apply:
               - RZ rotation with angle (pi/2)*x
               - RY rotation with angle pi*x
          2. Intermediate Hybrid Entanglement Layer:
             For each qubit j, apply CZ gates with two offsets: one with (j+5) mod n_qubits and one with (j+2) mod n_qubits.
             Only unique pairs of qubits are entangled to avoid duplicate operations.
          3. Second Encoding Block (Local Encoding with Fixed Phase Shift):
             For each qubit, for every feature in its partition, apply:
               - RZ rotation with angle (pi/2)*x
               - RZ rotation with a fixed phase shift δ, where δ = median(x) * delta_scale
               - RY rotation with angle pi*x
          4. Final Entanglement Layer (Ring Entanglement):
             Connect each qubit to its immediate neighbor using a CZ gate.

        Args:
            x (np.ndarray): Input data array of shape (80,).

        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Compute fixed phase shift δ using a robust measure (median) scaled by delta_scale
        delta = np.median(x) * self.delta_scale

        # ------------------- First Encoding Block -------------------
        # For each qubit, encode its assigned partition with RZ followed by RY rotations
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                angle_rz = (np.pi / 2) * x[idx]
                qml.RZ(phi=angle_rz, wires=[j])
                angle_ry = np.pi * x[idx]
                qml.RY(phi=angle_ry, wires=[j])

        # ------------------- Intermediate Hybrid Entanglement Layer -------------------
        # Determine offsets for entanglement patterns.
        # For a 10-qubit system, the offsets are 5 (diametrically opposed) and 2 (next-nearest neighbors).
        # For other cases, use n_qubits//2 for the first pattern and 2 for the second.
        offsets = [5, 2] if self.n_qubits == 10 else [self.n_qubits // 2, 2]
        for j in range(self.n_qubits):
            for offset in offsets:
                partner = (j + offset) % self.n_qubits
                # Ensure each pair is entangled only once
                if j < partner:
                    qml.CZ(wires=[j, partner])

        # ------------------- Second Encoding Block (with Fixed Phase Shift) -------------------
        # For each qubit, encode its assigned partition with RZ, then a fixed phase shift RZ, followed by RY rotations
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                angle_rz = (np.pi / 2) * x[idx]
                qml.RZ(phi=angle_rz, wires=[j])
                # Apply the fixed phase shift δ
                qml.RZ(phi=delta, wires=[j])
                angle_ry = np.pi * x[idx]
                qml.RY(phi=angle_ry, wires=[j])
                
        # ------------------- Final Entanglement Layer (Ring Entanglement) -------------------
        # Connect each qubit to its immediate neighbor in a cyclic fashion
        for j in range(self.n_qubits):
            neighbor = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, neighbor])
