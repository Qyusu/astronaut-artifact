import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PermutedAdaptiveLayeredEntanglementFeatureMap(BaseFeatureMap):
    """Permuted Adaptive Layered Entanglement Feature Map.

    This feature map first permutes the 80-dimensional PCA-reduced MNIST input using a predetermined
    permutation operator P to redistribute the features so that each block receives a balanced mix of
    high-variance and lower-variance components. The permuted feature vector y = P(x) is then partitioned
    into four non-overlapping blocks (each with 20 features) to be encoded on 10 qubits. 

    For Blocks 1 and 4 (k = 1 and 4), a standard dual-axis rotation sequence is applied: for each qubit j,
    the rotations are Rz(2π S_k · y_{20(k-1)+2j-1}) followed by Ry(2π S_k · y_{20(k-1)+2j}).
    In contrast, for Blocks 2 and 3 (k = 2 and 3), the rotation order is reversed (Ry followed by Rz) with
    fixed phase offsets δ₂ = π/8 (for Block 2) and δ₃ = π/4 (for Block 3).

    Each block is immediately followed by a local star entanglement layer implemented via controlled-Z (CZ)
    gates connecting a designated central qubit (qubit 0 in 0-indexed notation, corresponding to qubit 1 in 1-index)
    to all other qubits. Finally, a layered global entanglement is applied: first a ring entanglement using sequential
    CNOT gates forming a closed loop, then a global star entanglement via CZ gates connected to the central qubit.

    Optionally, noise-aware calibration can be applied in preprocessing to adjust gate operations based on
    device-specific error profiles, though this implementation provides a placeholder for such adjustments.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 n_blocks: int = 4,
                 scaling_factors: list = None,
                 permutation: np.ndarray = None,
                 delta2: float = np.pi/8,
                 delta3: float = np.pi/4,
                 noise_calibration: bool = False) -> None:
        """Initialize the Permuted Adaptive Layered Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            n_blocks (int, optional): Number of blocks (should be 4 for an 80-dimensional input). Default is 4.
            scaling_factors (list, optional): A list of adaptive scaling factors [S1, S2, S3, S4] for each block.
                                              If None, each scaling factor defaults to 1.0.
            permutation (np.ndarray, optional): A predetermined permutation array of length 80.
                                                If None, a default interleaving permutation is used.
            delta2 (float, optional): Fixed phase offset for Block 2. Default is π/8.
            delta3 (float, optional): Fixed phase offset for Block 3. Default is π/4.
            noise_calibration (bool, optional): Flag to enable noise-aware calibration in preprocessing.
                                                Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks

        if scaling_factors is None:
            self.scaling_factors = [1.0 for _ in range(n_blocks)]
        else:
            self.scaling_factors = scaling_factors

        # If no permutation is provided, use a default interleaving permutation.
        # This permutation interleaves four groups: for i in range(20): for j in range(4): index = i + 20*j
        if permutation is None:
            perm = []
            for i in range(20):
                for j in range(4):
                    perm.append(i + 20 * j)
            self.permutation = np.array(perm)
        else:
            self.permutation = permutation

        self.delta2 = delta2
        self.delta3 = delta3
        self.noise_calibration = noise_calibration

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Permuted Adaptive Layered Entanglement Feature Map.
        
        The 80-dimensional input x is first permuted using the operator P to yield y = P(x).
        The permuted vector y is then partitioned into four non-overlapping blocks of 20 features each.

        For each block k (k = 0,1,2,3 corresponding to Blocks 1,2,3,4):
          - For Blocks 1 and 4 (k = 0 and k = 3):
              For each qubit j (0-indexed), apply:
                  Rz(2π * S_k * y[20*k + 2*j])
                  Ry(2π * S_k * y[20*k + 2*j + 1])
          - For Blocks 2 and 3 (k = 1 and k = 2):
              For each qubit j, apply:
                  Ry(2π * S_k * y[20*k + 2*j])
                  Rz(2π * S_k * (y[20*k + 2*j + 1] + δ))
              where δ = δ₂ for k = 1 and δ = δ₃ for k = 2.
          - Immediately after the rotations in each block, a local star entanglement is applied by
            executing CZ gates between the central qubit (qubit 0) and all other qubits.

        After all blocks have been applied, a layered global entanglement is executed:
          1. A ring entanglement via sequential CNOT gates forming a closed loop.
          2. A global star entanglement via CZ gates with the central qubit.

        Optionally, noise-aware calibration can be applied in preprocessing to adjust gate operations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Optional: Apply noise-aware calibration if enabled (placeholder implementation).
        if self.noise_calibration:
            # Placeholder for noise calibration adjustments
            # For example, one could adjust rotation angles or gate parameters based on error profiles.
            pass

        # Apply the predetermined permutation: y = P(x)
        y = x[self.permutation]

        # Partition the permuted vector y into 4 blocks of 20 features each
        for block in range(self.n_blocks):
            block_offset = block * 20
            # Process each of the 10 qubits in the current block
            for j in range(self.n_qubits):
                # Determine the appropriate scaling factor for this block
                S_k = self.scaling_factors[block]
                # Compute the feature indices within this block
                index1 = block_offset + 2 * j      # corresponds to y_{20(k)+2j-1} in 1-indexed notation
                index2 = block_offset + 2 * j + 1    # corresponds to y_{20(k)+2j}

                if block == 0 or block == 3:
                    # Blocks 1 and 4: Standard dual-axis rotation (Rz then Ry)
                    angle_rz = 2 * np.pi * S_k * y[index1]
                    angle_ry = 2 * np.pi * S_k * y[index2]
                    qml.RZ(phi=angle_rz, wires=[j])
                    qml.RY(phi=angle_ry, wires=[j])
                else:
                    # Blocks 2 and 3: Reversed rotation order (Ry then Rz) with fixed phase offsets
                    angle_ry = 2 * np.pi * S_k * y[index1]
                    if block == 1:
                        phase = self.delta2
                    else:  # block == 2
                        phase = self.delta3
                    angle_rz = 2 * np.pi * S_k * (y[index2] + phase)
                    qml.RY(phi=angle_ry, wires=[j])
                    qml.RZ(phi=angle_rz, wires=[j])
            
            # Apply local star entanglement: Central qubit (qubit 0) entangled with all others via CZ gates
            for target in range(1, self.n_qubits):
                qml.CZ(wires=[0, target])
        
        # Apply layered global entanglement
        # 1. Ring entanglement: sequential CNOT gates forming a closed loop
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # 2. Global star entanglement: Central qubit (qubit 0) entangled with all others
        for target in range(1, self.n_qubits):
            qml.CZ(wires=[0, target])
