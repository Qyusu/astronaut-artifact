import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class InterleavedEncodingWithSparseGlobalConnectivity(BaseFeatureMap):
    """Interleaved Encoding with Sparse Global Connectivity feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by dividing it into 10 segments
    (one per qubit, assuming 10 qubits with each segment having 8 features). It implements two encoding
    blocks separated by a sparse global entanglement layer, and concludes with a final ring entanglement layer.

    Steps:
      1. First Encoding Block (Uniform Encoding):
         For each qubit, for every feature in its assigned segment, apply:
           - An RY rotation with angle π * x
           - An RZ rotation with angle (π/2) * x
         (This encodes the local information uniformly across all features.)

      2. Sparse Global Entanglement Layer (U_sparse):
         For each qubit j, couple it with:
           - Its immediate neighbor (j+1 modulo n_qubits)
           - The qubit three positions ahead (j+3 modulo n_qubits)
         Each unique CZ connection is applied only once.

      3. Second Encoding Block (Interleaved Encoding):
         For each qubit, the 8 features in its segment are processed in two parts:
           - For the first 4 features (indices 0-3 of the segment), apply the standard encoding order:
               RY (π*x) then RZ ((π/2)*x)
           - For the remaining 4 features (indices 4-7), apply the reversed order:
               RZ ((π/2)*x) then RY (π*x)
         This interleaving introduces a fixed phase effect that leverages interference.

      4. Final Entanglement Layer (U_final):
         A ring entanglement is established by applying a CZ gate between each qubit and its immediate neighbor.

    Note:
      - The input vector x must be of length 80.
      - Although the design is independent of the number of qubits, it is assumed here that 80 features are evenly
        distributed among the qubits (i.e., 80 % n_qubits == 0). For a 10-qubit system, each qubit gets 8 features.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Interleaved Encoding with Sparse Global Connectivity feature map.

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
        """Construct the quantum circuit for the Interleaved Encoding with Sparse Global Connectivity feature map.

        The circuit is structured as follows:
          1. First Encoding Block (Uniform Encoding):
             Each qubit is encoded with all its assigned features using RY followed by RZ rotations.
          2. Sparse Global Entanglement Layer (U_sparse):
             CZ gates are applied between each qubit and its (j+1) and (j+3) neighbors in a unique fashion.
          3. Second Encoding Block (Interleaved Encoding):
             For each qubit, the first half of its features (first 4) is processed in the standard order (RY then RZ),
             while the latter half (last 4) is processed in the reversed order (RZ then RY).
          4. Final Entanglement Layer (U_final):
             A ring of CZ gates connects each qubit with its immediate neighbor.

        Args:
            x (np.ndarray): Input data array of shape (80,).

        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate input dimension
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- First Encoding Block -------------------
        # For each qubit, apply for every feature in its segment: RY then RZ
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # Apply RY with angle π * x
                qml.RY(phi=np.pi * x[idx], wires=[j])
                # Apply RZ with angle (π/2) * x
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[j])

        # ------------------- Sparse Global Entanglement Layer (U_sparse) -------------------
        # Define the offsets for sparse connectivity: immediate neighbor and neighbor three positions ahead
        offsets = [1, 3]
        applied_pairs = set()
        for j in range(self.n_qubits):
            for offset in offsets:
                partner = (j + offset) % self.n_qubits
                # Use sorted tuple to avoid duplicate entanglement
                pair = tuple(sorted((j, partner)))
                if pair not in applied_pairs:
                    applied_pairs.add(pair)
                    qml.CZ(wires=[j, partner])

        # ------------------- Second Encoding Block (Interleaved Encoding) -------------------
        for j in range(self.n_qubits):
            start_idx = j * self.group_size
            # Process first half of the features in standard order: RY then RZ
            for idx in range(start_idx, start_idx + self.group_size // 2):
                qml.RY(phi=np.pi * x[idx], wires=[j])
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[j])
            # Process second half of the features in reversed order: RZ then RY
            for idx in range(start_idx + self.group_size // 2, start_idx + self.group_size):
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[j])
                qml.RY(phi=np.pi * x[idx], wires=[j])

        # ------------------- Final Entanglement Layer (U_final) -------------------
        # Establish a ring connectivity by coupling each qubit with its immediate neighbor
        for j in range(self.n_qubits - 1):
            qml.CZ(wires=[j, j + 1])
        # Close the ring by connecting the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
