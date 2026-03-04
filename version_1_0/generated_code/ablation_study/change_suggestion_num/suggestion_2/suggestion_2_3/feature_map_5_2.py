import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ReversedOrderReplicatedRingMapWithCrossEntanglement(BaseFeatureMap):
    """Reversed-Order Replicated Ring Map with Cross Entanglement feature map.

    This feature map encodes an 80-dimensional input by dividing it into segments, each mapped to a dedicated qubit.
    In the first encoding block, for each qubit the assigned features are embedded by applying an RZ rotation (with angle (π/2)*x)
    followed by an RY rotation (with angle π*x). An intermediate cross entanglement layer then couples diametrically opposed qubits
    (i.e., qubit i with qubit (i + n_qubits/2) mod n_qubits). In the second encoding block, the order of rotations is reversed:
    an RY rotation (with angle π*x) is applied first followed by an RZ rotation (with angle (π/2)*x).
    Finally, a ring entanglement layer connects adjacent qubits via CZ gates.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Reversed-Order Replicated Ring Map with Cross Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input will be divided equally among these qubits.

        Raises:
            ValueError: If 80 is not divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Reversed-Order Replicated Ring Map with Cross Entanglement feature map.
        
        The circuit consists of the following stages:
          1. First Encoding Block (Local Encoding):
             For each qubit, for every feature in its assigned segment, apply:
               - RZ rotation with angle (π/2) * x
               - RY rotation with angle π * x
          2. Intermediate Cross Entanglement Layer:
             Couple diametrically opposed qubits using CZ gates. For an even number of qubits, only unique pairs are applied.
          3. Second Encoding Block (Reversed Order):
             For each qubit, for every feature in its segment, apply:
               - RY rotation with angle π * x
               - RZ rotation with angle (π/2) * x
          4. Final Entanglement Layer:
             Create a ring entanglement by connecting each qubit with its neighbor using CZ gates.
        
        Args:
            x (np.ndarray): Input data array of shape (80,).
        
        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block -------------------
        # For each qubit, encode its assigned segment with RZ then RY rotations
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                angle_rz = (np.pi / 2) * x[idx]
                qml.RZ(phi=angle_rz, wires=j)
                angle_ry = np.pi * x[idx]
                qml.RY(phi=angle_ry, wires=j)

        # ------------------- Intermediate Cross Entanglement Layer -------------------
        # Couple diametrically opposed qubits: For even n_qubits, each unique pair is applied once
        if self.n_qubits % 2 == 0:
            for j in range(self.n_qubits // 2):
                partner = j + self.n_qubits // 2
                qml.CZ(wires=[j, partner])
        else:
            # For odd n_qubits, use all qubits (note: this may lead to duplicate connections for some pairs)
            for j in range(self.n_qubits):
                partner = (j + self.n_qubits // 2) % self.n_qubits
                qml.CZ(wires=[j, partner])

        # ------------------- Second Encoding Block (Reversed Order) -------------------
        # For each qubit, encode its assigned segment with RY then RZ rotations
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                angle_ry = np.pi * x[idx]
                qml.RY(phi=angle_ry, wires=j)
                angle_rz = (np.pi / 2) * x[idx]
                qml.RZ(phi=angle_rz, wires=j)

        # ------------------- Final Entanglement Layer -------------------
        # Create a ring entanglement by connecting each qubit with its immediate neighbor (cyclic)
        for j in range(self.n_qubits):
            neighbor = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, neighbor])
