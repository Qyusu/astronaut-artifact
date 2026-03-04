import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicInterleavedEncodingWithExtendedSparseConnectivity(BaseFeatureMap):
    """Dynamic Interleaved Encoding with Extended Sparse Connectivity feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by segmenting it into 10 groups of 8 features,
    where each qubit (assumed to be 10 in total) is assigned a group. The circuit consists of four parts:
      1. First Encoding Block: Each qubit applies fixed rotations: an RY rotation with angle π*x followed
         by an RZ rotation with angle (π/2)*x for every feature in its group. This preserves high-resolution local
         information.
      2. Intermediate Sparse Entanglement Layer (U_sparse): Implements CZ gates to create entanglement in a
         standard ring topology (nearest neighbors) and additional connections to qubits three and four positions away.
      3. Second (Dynamic) Encoding Block: For each qubit, the order of the rotation gates is chosen dynamically
         based on a per-qubit statistical analysis. The median of the 8 features in the group is computed, and
         each feature is compared to this threshold. For features with values above the median, the reversed gate
         order is applied (R_y followed by R_z); otherwise, the standard order is applied (R_z followed by R_y).
      4. Final Entanglement Layer (U_final): A concluding ring entanglement is established by connecting each
         qubit to its immediate neighbor.

    Note:
      - The input x must be an 80-dimensional vector.
      - Even though the design is independent of the qubit count, it is assumed that 80 features are evenly
        distributed among the qubits (i.e., 80 % n_qubits == 0). For a 10-qubit system, each qubit receives 8 features.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Dynamic Interleaved Encoding with Extended Sparse Connectivity feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 features.

        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic Interleaved Encoding with Extended Sparse Connectivity feature map.

        The circuit executes the following steps:
            1. First Encoding Block:
               For each qubit, for every feature in its assigned group, apply an RY rotation (angle = π*x)
               followed by an RZ rotation (angle = (π/2)*x).

            2. Intermediate Sparse Entanglement Layer (U_sparse):
               For each qubit j, apply CZ gates to connect the qubit with:
                   - Its nearest neighbor (j+1 modulo n_qubits).
                   - The qubit three positions away (j+3 modulo n_qubits).
                   - The qubit four positions away (j+4 modulo n_qubits).
               Each unique connection is applied only once.

            3. Second (Dynamic) Encoding Block:
               For each qubit, compute the median of its 8 features.
               Then, for each feature in the qubit's group:
                 - If the feature value is above the median, apply the reversed order: RY (π*x) then RZ ((π/2)*x).
                 - Otherwise (at or below the median), apply the standard order: RZ ((π/2)*x) then RY (π*x).

            4. Final Entanglement Layer (U_final):
               Establish a ring entanglement by applying CZ gates between each qubit and its immediate neighbor.

        Args:
            x (np.ndarray): Input data array of shape (80,).

        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block -------------------
        # For each qubit, encode its 8 features with RY then RZ rotations.
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RY rotation with angle π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[j])
                # Follow with RZ rotation with angle (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[j])

        # ------------------- Intermediate Sparse Entanglement Layer (U_sparse) -------------------
        # Each qubit j is connected to qubits (j+1), (j+3) and (j+4) modulo n_qubits
        offsets = [1, 3, 4]
        applied_pairs = set()
        for j in range(self.n_qubits):
            for offset in offsets:
                partner = (j + offset) % self.n_qubits
                # Ensure each CZ gate is applied only once
                pair = tuple(sorted((j, partner)))
                if pair not in applied_pairs:
                    applied_pairs.add(pair)
                    qml.CZ(wires=[j, partner])

        # ------------------- Second (Dynamic) Encoding Block -------------------
        # For each qubit, dynamically determine the order of rotations based on the median
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            # Extract the subgroup of 8 features for qubit j
            group_features = x[start_idx:end_idx]
            # Compute the median of the group's features
            median_val = np.median(group_features)
            
            # Apply encoding gate for each feature based on comparison with the median
            for local_idx, global_idx in enumerate(range(start_idx, end_idx)):
                feature_val = x[global_idx]
                if feature_val > median_val:
                    # Reversed order: apply RY then RZ
                    qml.RY(phi=np.pi * feature_val, wires=[j])
                    qml.RZ(phi=(np.pi / 2) * feature_val, wires=[j])
                else:
                    # Standard order: apply RZ then RY
                    qml.RZ(phi=(np.pi / 2) * feature_val, wires=[j])
                    qml.RY(phi=np.pi * feature_val, wires=[j])

        # ------------------- Final Entanglement Layer (U_final) -------------------
        # Establish a ring connectivity: apply CZ gates between each qubit and its immediate neighbor
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by connecting the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
