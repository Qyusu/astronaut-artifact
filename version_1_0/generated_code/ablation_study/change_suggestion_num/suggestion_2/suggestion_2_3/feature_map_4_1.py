import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Union, List


class VarianceAdjustedRingEntangledMap(BaseFeatureMap):
    """Variance-Adjusted Ring-Entangled Map feature map.

    This feature map segments the 80-dimensional PCA-reduced MNIST data into equal parts (default 10 segments),
    each assigned to a qubit. For each qubit, the 8 features in the segment are encoded sequentially using a pair
    of rotations: an RY gate followed by an RZ gate. The rotation angles are computed as:
        angle_y = k_y^(j) * x_i
        angle_z = k_z^(j) * x_i
    where k_y^(j) and k_z^(j) are scaling factors (which can be set globally or per segment).

    After the local encoding, a ring entanglement layer is applied using controlled-Z (CZ) gates between each qubit
    and its neighbor in a cyclic manner.

    The overall circuit is described by:
        Φ(x) = U_ent ( ⨂_(j=1)^(n_qubits) ∏_(k=1)^(group_size) [R_y(k_y^(j) * x_{segment_index}) followed by R_z(k_z^(j) * x_{segment_index})] ) |0>^(⊗ n_qubits),
    with the entanglement layer defined as:
        U_ent = ∏_(j=1)^(n_qubits) CZ(j, (j+1) mod n_qubits).

    Example default scaling factors are k_y = 2π and k_z = π.
    """

    def __init__(self, n_qubits: int, k_y: Union[float, List[float]] = 2 * np.pi, k_z: Union[float, List[float]] = np.pi) -> None:
        """Initialize the Variance-Adjusted Ring-Entangled Map feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input vector will be divided evenly among these qubits.
            k_y (float or list of floats, optional): Scaling factor(s) for the RY rotations. If a single float is provided,
                the same factor is applied to all qubits. Default is 2π.
            k_z (float or list of floats, optional): Scaling factor(s) for the RZ rotations. If a single float is provided,
                the same factor is applied to all qubits. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # Ensure that the 80-dimensional input can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

        # Process the scaling factors k_y
        if isinstance(k_y, (float, int)):
            self.k_y: List[float] = [float(k_y)] * self.n_qubits
        else:
            if len(k_y) != self.n_qubits:
                raise ValueError("Length of k_y list must match the number of qubits.")
            self.k_y = [float(ky) for ky in k_y]

        # Process the scaling factors k_z
        if isinstance(k_z, (float, int)):
            self.k_z: List[float] = [float(k_z)] * self.n_qubits
        else:
            if len(k_z) != self.n_qubits:
                raise ValueError("Length of k_z list must match the number of qubits.")
            self.k_z = [float(kz) for kz in k_z]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the Variance-Adjusted Ring-Entangled Map quantum circuit.

        The input data is divided into segments, each assigned to a unique qubit. For every qubit, each feature in the
        segment is encoded by applying an RY gate followed by an RZ gate. The rotation angles are scaled by the
        corresponding k_y and k_z factors respectively. Finally, a cyclic ring entanglement layer of CZ gates is applied
        to introduce global correlations.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Local feature encoding for each qubit
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            # For each feature in the segment, apply an RY followed by an RZ gate on qubit j
            for idx in range(start_idx, end_idx):
                # RY rotation with angle = k_y^(j) * x[idx]
                angle_y = self.k_y[j] * x[idx]
                qml.RY(phi=angle_y, wires=j)
                # RZ rotation with angle = k_z^(j) * x[idx]
                angle_z = self.k_z[j] * x[idx]
                qml.RZ(phi=angle_z, wires=j)

        # Apply the ring entanglement layer using CZ gates in a cyclic manner
        for j in range(self.n_qubits):
            next_qubit = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, next_qubit])
