import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class LocalGlobalOverlapMapWithAllToAllEntanglement(BaseFeatureMap):
    """Local-Global Overlap Map with All-to-All Entanglement feature map.

    In this feature map, the 80-dimensional, PCA-reduced, and normalized input is divided into segments and encoded locally
    on dedicated qubits using sequential RY and RZ rotations. Each qubit is then globally mixed via an additional RY rotation,
    where the rotation angle is given by π times the inner product of the full input vector with a fixed orthonormal vector
    specific to that qubit. Finally, an all-to-all entanglement layer is applied using CZ gates between every pair of qubits
    to generate robust inter-qubit correlations.

    The circuit realizes the following transformation:
      Φ(x) = U_ent^(all) [ ⨂_(j=1)^(n_qubits) { ∏_(k=1)^(group_size) [ RY(π x_{8(j-1)+k})  RZ((π/2) x_{8(j-1)+k}) ] RY(π ⟨w_j, x⟩) } ] |0⟩^(⊗n_qubits),
    where each ⟨w_j, x⟩ is the inner product between the input vector and a fixed orthonormal vector for qubit j, and
    U_ent^(all) = ∏_(i<j) CZ(i,j) represents the all-to-all entanglement layer.
    """

    def __init__(self, n_qubits: int, seed: int = 42,
                 local_y_scale: float = np.pi,
                 local_z_scale: float = np.pi / 2,
                 global_y_scale: float = np.pi) -> None:
        """Initialize the Local-Global Overlap Map with All-to-All Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The 80-dimensional input will be evenly divided among these qubits.
            seed (int, optional): Random seed for generating fixed global mixing vectors. Defaults to 42.
            local_y_scale (float, optional): Scaling factor for local RY rotations (typically π). Defaults to np.pi.
            local_z_scale (float, optional): Scaling factor for local RZ rotations (typically π/2). Defaults to np.pi/2.
            global_y_scale (float, optional): Scaling factor for the global RY rotation. Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.seed = seed
        self.local_y_scale = local_y_scale
        self.local_z_scale = local_z_scale
        self.global_y_scale = global_y_scale

        # Ensure that the 80-dimensional input can be evenly divided among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size = 80 // self.n_qubits

        # Generate fixed orthonormal vectors for global mixing for each qubit
        rng = np.random.default_rng(self.seed)
        A = rng.normal(size=(80, self.n_qubits))
        Q, _ = np.linalg.qr(A)
        self.global_vectors = [Q[:, j] for j in range(self.n_qubits)]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Local-Global Overlap Map with All-to-All Entanglement feature map.

        The 80-dimensional input is first normalized and then divided into local segments for each qubit.
        For each qubit:
          - Local encoding: Sequentially apply an RY rotation (angle = π * feature) followed by an RZ rotation (angle = (π/2) * feature)
            for each feature in its assigned segment.
          - Global mixing: Compute the inner product of the full normalized input with a fixed orthonormal vector, and apply an
            additional RY rotation with angle = π times this inner product.
        Finally, an all-to-all entanglement layer is applied by performing CZ gates between every pair of qubits.

        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Normalize the input vector to unit norm if not already normalized
        norm = np.linalg.norm(x)
        if norm > 0:
            x_norm = x / norm
        else:
            x_norm = x

        # Local encoding and global mixing for each qubit
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            # Apply local rotations for the segment assigned to qubit j
            for k in range(start_idx, end_idx):
                # Local RY rotation: angle = local_y_scale * feature (π * feature)
                qml.RY(phi=self.local_y_scale * x_norm[k], wires=j)
                # Local RZ rotation: angle = local_z_scale * feature ((π/2) * feature)
                qml.RZ(phi=self.local_z_scale * x_norm[k], wires=j)

            # Global mixing: compute the inner product with the fixed orthonormal vector for qubit j
            inner_product = np.dot(self.global_vectors[j], x_norm)
            qml.RY(phi=self.global_y_scale * inner_product, wires=j)

        # All-to-all entanglement: apply CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
