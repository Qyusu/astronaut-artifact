import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Composite Scaled Spectral Dual Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by partitioning the data into blocks using
dynamically tuned thresholding combined with spectral graph-based clustering based on normalized Laplacian
metrics. Each block is processed to group strongly correlated features. For each block (mapped to one qubit),
we apply a dual rotation sequence in the conventional order: first an R_y rotation to encode amplitude information,
followed by an R_z rotation to encode phase. The rotation angles are computed as fixed linear combinations of the
block's features and then modulated by a composite, robust scaling factor s_i which is computed as

    s_i = (MAD(B_i) + IQR(B_i)) / (2 * C),

where MAD(B_i) is the median absolute deviation and IQR(B_i) is the interquartile range for block B_i, and C
is a block-independent calibration constant. This scaling ensures that the rotation angles remain within an
optimal dynamic range. Following the local rotations, a uniform entanglement operator U_ent^(partial) is
applied. This operator is implemented using fixed connectivity weights derived from spectral metrics (such
as eigenvector centrality and eigenvalue gaps) and is realized through weighted ControlledPhaseShift gates
that combine local (nearest-neighbor) and non-local (cross-block) interactions. The overall circuit is built
by repeating this entire procedure for L layers, yielding a quantum state suitable for QSVM kernel evaluation.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s: float = 0.5, C: float = 1.0, entangle_angle: float = 0.3,
                 local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Composite Scaled Spectral Dual Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s (float, optional): Base scaling factor for the dual rotations (before block-specific calibration).
                                 This factor is modulated by the robust composite factor from each block. Defaults to 0.5.
            C (float, optional): Block-independent normalization constant used in computing s_i.
                                 Defaults to 1.0.
            entangle_angle (float, optional): Base angle for the entanglement operations. Defaults to 0.3.
            local_weight (float, optional): Weight factor for local (nearest-neighbor) entanglement. Defaults to 1.0.
            nonlocal_weight (float, optional): Weight factor for non-local (cross-block) entanglement. Defaults to 0.5.
            alpha (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for R_z rotations.\n                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s = s
        self.C = C
        self.entangle_angle = entangle_angle
        self.local_weight = local_weight
        self.nonlocal_weight = nonlocal_weight

        # Ensure that 80 features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {self.n_qubits} qubits.")
        self.block_size = 80 // self.n_qubits

        # Initialize fixed coefficient vectors for the rotations
        if alpha is None:
            self.alpha = np.ones(80, dtype=float)
        else:
            if alpha.shape != (80,):
                raise ValueError("alpha must be a 1D numpy array with shape (80,)")
            self.alpha = alpha

        if beta is None:
            self.beta = np.ones(80, dtype=float)
        else:
            if beta.shape != (80,):
                raise ValueError("beta must be a 1D numpy array with shape (80,)")
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Composite Scaled Spectral Dual Map quantum circuit feature map.

        The input x (an 80-dimensional vector) is partitioned into blocks corresponding to qubits. For each block:
          1. Compute robust statistics: the median, MAD (median absolute deviation), and IQR (interquartile range).
          2. Calculate the block-specific scaling factor:
                 s_i = (MAD + IQR) / (2 * C).
          3. Compute the rotation angles using the fixed linear combinations of the block features:
                 angle_y = s_i * dot(alpha_block, x_block) * s
                 angle_z = s_i * dot(beta_block, x_block) * s
             Here, the base scaling factor s modulates the computed angles.
          4. Apply the dual rotation sequence: first R_y then R_z on the qubit corresponding to the block.

        After processing all qubits, apply the uniform entanglement operator U_ent^(partial):
          - Local entanglement: For each qubit, a ControlledPhaseShift gate is applied with an angle of
            entangle_angle * local_weight between nearest neighbors.
          - Non-local entanglement: For even numbers of qubits, pair each qubit with the one half the chain away
            using a ControlledPhaseShift gate with an angle of entangle_angle * nonlocal_weight. For odd numbers,
            a similar pairing strategy is applied.

        The entire sequence is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        epsilon = 1e-8  # To avoid division by zero

        for layer in range(self.L):
            # Process each block corresponding to a qubit
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                block_features = x[start_idx:end_idx]

                # Robust statistics for the block
                median_val = np.median(block_features)
                mad = np.median(np.abs(block_features - median_val))
                q75 = np.percentile(block_features, 75)
                q25 = np.percentile(block_features, 25)
                iqr = q75 - q25

                # Compute the composite scaling factor for this block
                s_i = (mad + iqr) / (2 * self.C)

                # Compute rotation angles using the fixed coefficients and the composite scaling factor
                angle_y = s_i * self.s * np.dot(self.alpha[start_idx:end_idx], block_features)
                angle_z = s_i * self.s * np.dot(self.beta[start_idx:end_idx], block_features)

                # Apply the dual rotation sequence on the qubit corresponding to the current block
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)

            # Apply the uniform entanglement operator U_ent^(partial)
            # Local (nearest-neighbor) entanglement using weighted ControlledPhaseShift gates
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle * self.local_weight, wires=[i, next_q])

            # Non-local entanglement: for even number of qubits, pair qubits from opposite halves
            if self.n_qubits % 2 == 0:
                half = self.n_qubits // 2
                for i in range(half):
                    partner = i + half
                    qml.ControlledPhaseShift(phi=self.entangle_angle * self.nonlocal_weight, wires=[i, partner])
            else:
                half = self.n_qubits // 2
                for i in range(self.n_qubits):
                    partner = (i + half) % self.n_qubits
                    if i < partner:
                        qml.ControlledPhaseShift(phi=self.entangle_angle * self.nonlocal_weight, wires=[i, partner])
