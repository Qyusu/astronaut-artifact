import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridNormalizedPreprocessingWithRegularizedGlobalCouplingFeatureMap(BaseFeatureMap):
    """Hybrid Normalized Preprocessing with Regularized Global Coupling feature map.

    This feature map preprocesses an 80-dimensional input vector by first applying a blended transformation
    T_blend = beta * T + (1 - beta) * I, where T is a fixed orthogonal transformation (e.g., derived from PCA)
    and I is the identity. This operation reorders correlated features while preserving individual feature
    characteristics. The transformed vector is then normalized using min-max scaling so that its dynamic range
    is uniformly calibrated. The normalized vector, \(\bar{x}\), is partitioned into B disjoint blocks, each
    of size S = 80/B. For each block b, offline-determined parameters—a cyclic shift δ_b and a scaling factor
    λ_b—are applied to modulate the encoding. In each encoding layer l (l = 1, …, L), within block b the features
    are paired in a cyclically shifted order. In 0-indexed notation (with i running from 1 to P where P = S/2), the
    pair is defined as:

        first_index  = ((2*i - 1 + δ_b*(l-1)) mod S)
        second_index = ((2*i     + δ_b*(l-1)) mod S)

    The rotation angles are then computed as

        angle = 2π · α · λ_b · (feature value),

    where α is a fixed reduction factor (default 0.95). Each pair is encoded by a controlled-Rz gate followed
    by an Ry rotation. Within each block, qubits are assigned via a cyclic modulo procedure (e.g., a block b
    is mapped to all qubits q satisfying q mod B == b). Following the block-wise encoding, a local nearest-neighbor
    entanglement is applied (using CZ gates in cyclic order) to cement strong intra-block correlations.
    Moreover, every third layer (i.e., when l mod 3 == 0) a global entanglement operator is interleaved to
    softly couple qubits across blocks, thereby capturing long-range feature correlations while avoiding
    excessive entanglement. This design, rooted in robust, rotation-invariant preprocessing and global coupling,
    preserves the strictly linear and non-trainable nature of the encoding while improving resilience against
    adversarial perturbations.

    Hyperparameters:
      n_qubits     (int): Number of qubits in the simulator. Default is 10.
      reps         (int): Number of encoding layers L. Default is 4.
      B            (int): Number of disjoint blocks. Default is 4.
      T            (np.ndarray): Fixed 80x80 orthogonal transformation matrix. If None, defaults to the identity.
      beta         (float): Blending parameter for T_blend, in [0, 1]. Default is 0.5.
      alpha        (float): Reduction factor for rotation angles. Default is 0.95.
      delta_list   (List[int]): List of cyclic shift constants δ_b for each block (length B). Default is [1, 1, 1, 1].
      scaling_list (List[float]): List of scaling factors λ_b for each block (length B). Default is [1.0, 1.0, 1.0, 1.0].
    """
    def __init__(self, n_qubits: int = 10, reps: int = 4, B: int = 4, T: np.ndarray = None, beta: float = 0.5,
                 alpha: float = 0.95, delta_list: list = None, scaling_list: list = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.reps = reps
        self.B = B
        self.input_size = 80
        if self.input_size % self.B != 0:
            raise ValueError(f"The number of blocks B must evenly divide {self.input_size}.")
        self.S = self.input_size // self.B  # Block size
        if self.S % 2 != 0:
            raise ValueError("Each block must have an even number of features to form pairs.")
        self.P = self.S // 2  # Number of pairs per block
        self.T = T if T is not None else np.eye(self.input_size)
        self.beta = beta
        self.T_blend = self.beta * self.T + (1 - self.beta) * np.eye(self.input_size)
        self.alpha = alpha
        self.delta_list = delta_list if delta_list is not None and len(delta_list) == B else [1] * B
        self.scaling_list = scaling_list if scaling_list is not None and len(scaling_list) == B else [1.0] * B

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        min_val = np.min(vec)
        max_val = np.max(vec)
        if max_val - min_val < 1e-8:
            return vec
        return (vec - min_val) / (max_val - min_val)
        
    def _get_block_qubits(self, b: int) -> list:
        return [q for q in range(self.n_qubits) if q % self.B == b]

    def feature_map(self, x: np.ndarray) -> None:
        if x.shape[0] != self.input_size:
            raise ValueError(f"Input vector must have {self.input_size} features.")
        
        # Apply blended transformation: x' = T_blend * x
        x_prime = self.T_blend.dot(x)
        # Normalize the transformed vector
        x_bar = self._normalize(x_prime)
        
        # Partition x_bar into B disjoint blocks (each of length S)
        blocks = [x_bar[i * self.S:(i + 1) * self.S] for i in range(self.B)]
        
        # Loop over encoding layers l = 1, ..., reps
        for l in range(1, self.reps + 1):
            for b in range(self.B):
                block = blocks[b]
                delta_b = self.delta_list[b]
                lambda_b = self.scaling_list[b]
                block_qubits = self._get_block_qubits(b)
                num_qubits_block = len(block_qubits)
                for i in range(1, self.P + 1):
                    first_idx = ((2 * i - 1 + delta_b * (l - 1)) % self.S)
                    second_idx = ((2 * i + delta_b * (l - 1)) % self.S)
                    feature1 = float(block[first_idx])
                    feature2 = float(block[second_idx])
                    angle_crz = 2 * np.pi * self.alpha * lambda_b * feature1
                    angle_ry = 2 * np.pi * self.alpha * lambda_b * feature2
                    r = (i - 1) % num_qubits_block
                    target_wire = block_qubits[r]
                    control_wire = block_qubits[(r + 1) % num_qubits_block]
                    qml.CRZ(phi=angle_crz, wires=[control_wire, target_wire])
                    qml.RY(phi=angle_ry, wires=[target_wire])
                if num_qubits_block > 1:
                    for j in range(num_qubits_block):
                        qml.CZ(wires=[block_qubits[j], block_qubits[(j + 1) % num_qubits_block]])
            if l % 3 == 0:
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CZ(wires=[i, j])
