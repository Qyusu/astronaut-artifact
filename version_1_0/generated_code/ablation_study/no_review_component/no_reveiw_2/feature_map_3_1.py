import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualRoundInterleavedPauliHadamardFeatureMap(BaseFeatureMap):
    """Dual-Round Interleaved Pauli with Hadamard Enhanced Entanglement feature map.
    
    This feature map employs a dual-round encoding strategy to capture richer feature interactions via
    redundant, complementary representations. For an input 80-dimensional vector, the encoding proceeds as follows:
      
    1. Round 1 Encoding:
       - The input vector is divided into n_qubits blocks. For a 10-qubit system, each block contains 8 features.
       - For each qubit q (q = 0,..., n_qubits-1), the block of features is encoded by applying a series of Pauli rotations.
         The rotations are applied in a cyclic order: RX, RY, RZ. Each rotation angle is given by π times the feature value.
       
    2. Round 2 Encoding:
       - A fixed permutation is applied to the feature blocks to redistribute them across qubits. Here, we implement a simple
         cyclic shift by a user-specified offset (default is 1). In other words, for qubit q the features used in round 2 are
         taken from block ((q - permutation_offset) mod n_qubits) of the original input.
       - A complementary cyclic order of rotations [RY, RZ, RX] is applied during this round to provide a redundant, yet
         complementary encoding of the features.
       
    3. Hadamard Layer (U_H):
       - A Hadamard gate is applied on each qubit to create a balanced superposition, enhancing interference effects.
       
    4. Local Entanglement (U_local):
       - A ring of CNOT gates is applied, where each qubit controls its neighbor (with the last qubit controlling the first),
         to establish strong intra-qubit (local) correlations.
       
    5. Global Entanglement (U_global):
       - Finally, an all-to-all CZ gate configuration is used to generate global entanglement among all qubits.
       
    Overall, the circuit implements the operation:

       |Φ(x)> = U_global · U_local · U_H · (Encoding Round 2 · Encoding Round 1) |0>^(⊗n)
       
    Note:
       - The input x is expected to be an 80-dimensional vector. Thus, the length of x must be divisible by n_qubits.
       - In a 10-qubit system, each qubit encodes 8 features per round.

    Hyperparameters:
      n_qubits (int): Number of qubits in the circuit.
      permutation_offset (int): Offset for the cyclic permutation used in round 2 encoding. Defaults to 1.
    """

    def __init__(self, n_qubits: int, permutation_offset: int = 1) -> None:
        """Initialize the Dual-Round Interleaved Pauli with Hadamard Enhanced Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. The input length must be divisible by n_qubits.
            permutation_offset (int, optional): Offset for cyclic permutation in round 2 encoding. Defaults to 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.permutation_offset: int = permutation_offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Round Interleaved Pauli with Hadamard Enhanced Entanglement feature map.

        The encoding is carried out in two rounds as follows:

        Round 1 Encoding:
          - Partition the input vector x into n_qubits blocks. For each qubit q, use the block:
              [ x[q * block_size], ..., x[(q+1)*block_size - 1] ]
          - For each feature in the block, apply a Pauli rotation chosen cyclically in the order:
              RX, RY, RZ
          - Each rotation angle is π times the feature value.

        Round 2 Encoding:
          - Apply a fixed cyclic permutation to the blocks using the specified permutation_offset.
          - For qubit q, take the block from index ((q - permutation_offset) mod n_qubits).
          - Apply a complementary cyclic ordering of rotations: RY, RZ, RX

        After encoding, apply the following layers sequentially:
          U_H      : A Hadamard gate on each qubit.
          U_local  : A ring of CNOT gates connecting neighboring qubits.
          U_global : An all-to-all CZ gate configuration entangling every pair of qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Its length must be divisible by n_qubits.
        """
        total_features: int = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input feature vector length {total_features} is not divisible by n_qubits {self.n_qubits}.")
        block_size: int = total_features // self.n_qubits

        # ----------- Round 1 Encoding: Using cyclic Pauli rotations [RX, RY, RZ] -----------
        for q in range(self.n_qubits):
            start_idx: int = q * block_size
            end_idx: int = start_idx + block_size
            block_features = x[start_idx:end_idx]
            for j, feature_val in enumerate(block_features):
                angle: float = np.pi * feature_val
                # Cyclic order for round 1: RX, RY, RZ
                if j % 3 == 0:
                    qml.RX(phi=angle, wires=[q])
                elif j % 3 == 1:
                    qml.RY(phi=angle, wires=[q])
                else:  # j % 3 == 2
                    qml.RZ(phi=angle, wires=[q])

        # ----------- Round 2 Encoding: Permutation with complementary cyclic rotations [RY, RZ, RX] -----------
        for q in range(self.n_qubits):
            # Determine source block index using cyclic permutation
            source_q: int = (q - self.permutation_offset) % self.n_qubits
            start_idx: int = source_q * block_size
            end_idx: int = start_idx + block_size
            permuted_block = x[start_idx:end_idx]
            for j, feature_val in enumerate(permuted_block):
                angle: float = np.pi * feature_val
                # Complementary cyclic order for round 2: RY, RZ, RX
                if j % 3 == 0:
                    qml.RY(phi=angle, wires=[q])
                elif j % 3 == 1:
                    qml.RZ(phi=angle, wires=[q])
                else:  # j % 3 == 2
                    qml.RX(phi=angle, wires=[q])

        # ----------- Hadamard Layer (U_H): Apply H gate on each qubit -----------
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # ----------- Local Entanglement (U_local): Ring of CNOT gates -----------
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # ----------- Global Entanglement (U_global): All-to-all CZ gates -----------
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
