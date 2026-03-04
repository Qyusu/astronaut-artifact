import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingBlockInterleavedFeatureMapV4(BaseFeatureMap):
    """Overlapping Block Interleaved Feature Map V4.

    This feature map partitions the 80-dimensional normalized PCA data across qubits using overlapping blocks.
    For each qubit q (indexed from 0 to n_qubits-1):
      - A primary block of 8 consecutive features is assigned: features 8*q to 8*q+7.
      - An overlapping block of 4 features is drawn from the subsequent block via modulo arithmetic: 
          overlapping indices = (8*(q+1) + j - 1) mod 80 for j=1,...,4.
      In the primary rotation layer, each of the 8 features is encoded using a rotation gate with an angle = π*x.
      The rotation axis is chosen as follows:
        - For the k-th feature in the block (1-indexed), if k is odd, RZ is applied.
        - If k is even, RY is applied.
      Next, an overlapping rotation layer encodes the 4 shared features via RX rotations.
      After encoding the features locally, a local entanglement layer is applied using pairwise CNOT gates connecting
      each qubit to its adjacent neighbor, followed by a global ring entanglement layer that cyclically links all qubits.

    The complete circuit is given by:
      U(x) = U_global * U_local * ( ⨂_(q=0)^(n_qubits-1) U^(q)(x) )
    where U^(q)(x) = U_overlap^(q)(x) U_primary^(q)(x).

    The quantum kernel is defined as:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Overlapping Block Interleaved Feature Map V4.

        Args:
            n_qubits (int): Number of qubits (should be 10 for the current simulator).
            scale (float, optional): Scaling factor for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping Block Interleaved Feature Map V4.

        The circuit performs the following operations:
          1. For each qubit q (0-indexed):
             a. Primary Rotation Layer: Apply 8 rotation gates on qubit q with angles π * x[primary_index].
                For the k-th feature in the primary block (k=0,...,7), if (k+1) is odd use RZ, if even use RY.
             b. Overlapping Rotation Layer: Apply 4 RX rotation gates on qubit q with angles π * x[overlap_index].
                The overlapping block indices are computed as: (8*(q+1) + j - 1) mod 80 for j = 1,...,4.
          2. Local Entanglement Layer: Apply pairwise CNOT gates connecting each qubit to its adjacent neighbor.
          3. Global Ring Entanglement Layer: Apply another set of CNOT gates connecting each qubit to its adjacent neighbor in a cyclic manner.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data x must be an 80-dimensional vector.")

        # Step 1: Apply per-qubit rotations (Primary followed by Overlapping layers)
        for q in range(self.n_qubits):
            # Primary Rotation Layer for qubit q
            primary_start = 8 * q
            for k in range(8):
                feature_index = primary_start + k
                angle = self.scale * x[feature_index]
                # Use 1-indexed position for decision: if (k+1) is odd, use RZ; if even, use RY
                if (k + 1) % 2 != 0:
                    qml.RZ(phi=angle, wires=[q])
                else:
                    qml.RY(phi=angle, wires=[q])

            # Overlapping Rotation Layer for qubit q
            # For j=1,...,4: compute overlapping feature index = (8*(q+1) + j - 1) mod 80
            for j in range(1, 5):
                overlap_index = (8 * (q + 1) + j - 1) % 80
                angle = self.scale * x[overlap_index]
                qml.RX(phi=angle, wires=[q])

        # Step 2: Local Entanglement Layer - Connect each qubit to its adjacent neighbor
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 3: Global Ring Entanglement Layer - Cyclically link all qubits
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
