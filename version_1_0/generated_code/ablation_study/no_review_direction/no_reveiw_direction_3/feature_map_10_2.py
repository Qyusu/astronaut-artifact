import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HierarchicalBlockPartitioningWithExtendedGroupInteractionEntanglementMap(BaseFeatureMap):
    """Hierarchical Block Partitioning with Extended Group Interaction Entanglement Map.

    This feature map partitions an 80-dimensional input into 10 segments of 8 features per qubit. For each qubit,
    the 8 features are divided into two blocks:
      - Block A (features 1–4): encoded with the rotation sequence R_z → R_x → R_y, with
        angles scaled by (π/2, π/3, π) respectively.
      - Block B (features 5–8): encoded with the rotation sequence R_y → R_x → R_z, with
        angles scaled by (π, π/3, π/2) respectively.

    After local encoding, an entanglement network is applied via three layers of CZ gates:
      • U_ring: connects adjacent qubits.
      • U_skip: connects qubits two apart.
      • U_long: connects qubits three apart.

    A hierarchical group interaction layer U_group is then introduced. The 10 qubits are divided
    into two subgroups (qubits 1–5 and 6–10). For each index j from 1 to 5 (or 0 to 4 in 0-indexing), a
    three-qubit CCZ gate is applied to qubits: j (from the first group), j + 5 (from the second group),
    and the next qubit in the second group (cyclically). The CCZ gate is implemented via a Hadamard-Toffoli-
    Hadamard decomposition.

    Finally, global encoding is performed on each qubit by applying two rotations:
      - An R_y rotation with an angle given by π multiplied by the inner product between the input x and
        the composite projection vector (v_j + h_j)/√2.
      - An R_z rotation with angle π multiplied by the inner product between x and a fixed Fourier-inspired
        projection vector f_j.

    The overall circuit is given by:
      Φ(x) = [⊗_j R_z(π⟨f_j,x⟩) R_y(π⟨(v_j+h_j)/√2,x⟩)] · U_group · U_long · U_skip · U_ring ·
             [⊗_j { local encoding }]|0⟩^(⊗n_qubits).
    """

    def __init__(
        self,
        n_qubits: int,
        local_dim: int = 8,
        norm_constants: np.ndarray = None,
        w_v: float = 1.0,
        w_h: float = 1.0,
        v_vectors: np.ndarray = None,
        h_vectors: np.ndarray = None,
        f_vectors: np.ndarray = None,
        seed: int = 42
    ) -> None:
        """
        Initialize the Hierarchical Block Partitioning with Extended Group Interaction Entanglement Map.

        Args:
            n_qubits (int): Number of qubits (ideally 10 for an 80-dimensional input).
            local_dim (int, optional): Number of features per qubit segment. Defaults to 8.
            norm_constants (np.ndarray, optional): Array of shape (n_qubits, local_dim) containing refined scaling
                constants C_{j,k}. If None, a matrix of ones is used.
            w_v (float, optional): Weight for the v projection vector in global encoding. Defaults to 1.0.
            w_h (float, optional): Weight for the h projection vector in global encoding. Defaults to 1.0.
            v_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for projection vectors v_j.
                If None, random normalized vectors are generated.
            h_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for projection vectors h_j.
                If None, alternating sign normalized vectors are generated.
            f_vectors (np.ndarray, optional): Array of shape (n_qubits, n_qubits*local_dim) for Fourier-inspired
                projection vectors f_j. If None, cosine-based normalized vectors are generated.
            seed (int, optional): Random seed for reproducibility. Defaults to 42.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.local_dim: int = local_dim
        self.total_dim: int = self.n_qubits * self.local_dim  # For example, 10 qubits * 8 features = 80
        self.w_v: float = w_v
        self.w_h: float = w_h
        self.seed: int = seed
        np.random.seed(self.seed)

        # Set up normalization constants for local encoding
        if norm_constants is None:
            self.norm_constants = np.ones((self.n_qubits, self.local_dim))
        else:
            if norm_constants.shape != (self.n_qubits, self.local_dim):
                raise ValueError(f"norm_constants must have shape ({self.n_qubits}, {self.local_dim})")
            self.norm_constants = norm_constants

        # Set up projection vectors
        # v_vectors
        if v_vectors is None:
            self.v_vectors = np.zeros((self.n_qubits, self.total_dim))
            for j in range(self.n_qubits):
                vec = np.random.randn(self.total_dim)
                norm = np.linalg.norm(vec)
                self.v_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if v_vectors.shape != (self.n_qubits, self.total_dim):
                raise ValueError(f"v_vectors must have shape ({self.n_qubits}, {self.total_dim})")
            self.v_vectors = v_vectors

        # h_vectors
        if h_vectors is None:
            self.h_vectors = np.zeros((self.n_qubits, self.total_dim))
            for j in range(self.n_qubits):
                # Create an alternating sign vector
                vec = np.array([1 if (i + j) % 2 == 0 else -1 for i in range(self.total_dim)], dtype=float)
                norm = np.linalg.norm(vec)
                self.h_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if h_vectors.shape != (self.n_qubits, self.total_dim):
                raise ValueError(f"h_vectors must have shape ({self.n_qubits}, {self.total_dim})")
            self.h_vectors = h_vectors

        # f_vectors: Fourier-inspired projection vectors
        if f_vectors is None:
            self.f_vectors = np.zeros((self.n_qubits, self.total_dim))
            for j in range(self.n_qubits):
                vec = np.cos(2 * np.pi * (np.arange(self.total_dim) + j) / self.total_dim)
                norm = np.linalg.norm(vec)
                self.f_vectors[j] = vec / norm if norm != 0 else vec
        else:
            if f_vectors.shape != (self.n_qubits, self.total_dim):
                raise ValueError(f"f_vectors must have shape ({self.n_qubits}, {self.total_dim})")
            self.f_vectors = f_vectors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Hierarchical Block Partitioning with Extended Group Interaction Entanglement Map.

        The circuit performs the following steps on the input x (of shape (n_qubits*local_dim,)):

        1. Local Encoding:
           For each qubit j, the 8 features (from x) are partitioned into two blocks:
             • Block A (features indices 0–3): for each k in 0,1,2,3:
                 - R_z with angle = (π/2) * C_{j,k} * x[8*j+k]
                 - R_x with angle = (π/3) * C_{j,k} * x[8*j+k]
                 - R_y with angle = π * C_{j,k} * x[8*j+k]
             • Block B (features indices 4–7): for each k in 4,5,6,7:
                 - R_y with angle = π * C_{j,k} * x[8*j+k]
                 - R_x with angle = (π/3) * C_{j,k} * x[8*j+k]
                 - R_z with angle = (π/2) * C_{j,k} * x[8*j+k]

        2. Entanglement Network:
           Four layers are applied in sequence:
             • U_ring: CZ gates between adjacent qubits.
             • U_skip: CZ gates between qubits two apart.
             • U_long: CZ gates between qubits three apart.
             • U_group: Hierarchical group interaction via CCZ gates. The qubits are split into two groups:
                         group1: qubits 0–(n_qubits/2 - 1), group2: qubits (n_qubits/2)–(n_qubits - 1).
                         For each index j in group1, a CCZ gate is applied on qubits:
                           [j, j + n_qubits/2, ( (j+1) mod (n_qubits/2) ) + n_qubits/2].
                           The CCZ is implemented via a Hadamard-Toffoli-Hadamard decomposition.

        3. Global Encoding:
           For each qubit j:
             • Compute the composite projection vector as (v_j + h_j) / √2.
             • Apply an R_y rotation with angle = π * ⟨(v_j+h_j)/√2, x⟩.
             • Apply an R_z rotation with angle = π * ⟨f_j, x⟩.

        Args:
            x (np.ndarray): Input data of shape (n_qubits*local_dim,). For example, with 10 qubits and 8 features each, x.shape should be (80,).
        """
        if x.shape[0] != self.total_dim:
            raise ValueError(f"Input x must have dimension {self.total_dim}, but got {x.shape[0]}")

        # Step 1: Local Encoding
        for j in range(self.n_qubits):
            base_index = j * self.local_dim
            # Block A: features indices 0–3
            for k in range(0, 4):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
            # Block B: features indices 4–7
            for k in range(4, 8):
                idx = base_index + k
                scale = self.norm_constants[j, k]
                qml.RY(phi=np.pi * scale * x[idx], wires=[j])
                qml.RX(phi=(np.pi / 3) * scale * x[idx], wires=[j])
                qml.RZ(phi=(np.pi / 2) * scale * x[idx], wires=[j])

        # Step 2: Entanglement Network
        # U_ring: CZ between adjacent qubits
        for j in range(self.n_qubits):
            target = (j + 1) % self.n_qubits
            qml.CZ(wires=[j, target])

        # U_skip: CZ between qubits two apart
        for j in range(self.n_qubits):
            target = (j + 2) % self.n_qubits
            qml.CZ(wires=[j, target])

        # U_long: CZ between qubits three apart
        for j in range(self.n_qubits):
            target = (j + 3) % self.n_qubits
            qml.CZ(wires=[j, target])

        # U_group: Hierarchical group interaction using CCZ gates
        if self.n_qubits % 2 != 0:
            raise ValueError("U_group requires an even number of qubits to form two equal subgroups.")
        group_size = self.n_qubits // 2
        
        # Helper function to apply a CCZ gate using Hadamard and Toffoli
        def _apply_ccz(control1: int, control2: int, target: int) -> None:
            qml.Hadamard(wires=[target])
            qml.Toffoli(wires=[control1, control2, target])
            qml.Hadamard(wires=[target])

        # For each index j in the first group, apply CCZ on qubits: j, j + group_size, and the next qubit in group2 (cyclic)
        for j in range(group_size):
            qubit1 = j
            qubit2 = j + group_size
            qubit3 = ((j + 1) % group_size) + group_size
            _apply_ccz(qubit1, qubit2, qubit3)

        # Step 3: Global Encoding
        # For each qubit, apply global rotations based on projection vectors
        for j in range(self.n_qubits):
            # Compute composite projection vector as (v_j + h_j) / sqrt(2)
            composite = (self.v_vectors[j] + self.h_vectors[j]) / np.sqrt(2)
            angle_global_ry = np.pi * np.dot(composite, x)
            qml.RY(phi=angle_global_ry, wires=[j])

            angle_global_rz = np.pi * np.dot(self.f_vectors[j], x)
            qml.RZ(phi=angle_global_rz, wires=[j])
