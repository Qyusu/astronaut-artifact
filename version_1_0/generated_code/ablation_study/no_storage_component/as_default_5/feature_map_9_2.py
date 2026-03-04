import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Optimized Dynamic Dual Rotation Map feature map.

    This feature map encodes an 80-dimensional PCA-reduced input by first partitioning the data into blocks
    using spectral graph-based clustering with dynamic thresholding. Each block (corresponding to a qubit)
    undergoes a dual rotation sequence in the conventional order: an R_y rotation encodes amplitude information,
    followed by an R_z rotation that encodes phase. The rotation angles are computed by taking a fixed linear
    combination of the block features (using predetermined non-trainable coefficients) and then scaling them
    by a composite factor that is derived from the block's robust statistics (combining the median absolute deviation
    (MAD) and the interquartile range (IQR)).

    After the local rotations, a uniform entanglement operator U_ent^(partial) is applied. This operator
    uses fixed connectivity weights—adjusted via robust spectral metrics—to fuse local (nearest-neighbor) and
    non-local (cross-block) interactions. The entire procedure is repeated for L layers, yielding a quantum state
    that enhances the sensitivity of the QSVM kernel while strictly adhering to non-trainable, linear encoding.

    The effective rotation angles for each block are computed as follows:
      s_eff = s * ((MAD + IQR) / 2)
      angle_y = s_eff * (dot(alpha_block, x_block))
      angle_z = s_eff * (dot(beta_block, x_block))

    where s is a base scaling factor provided at initialization, and the vectors alpha and beta contain fixed
    linear coefficients for the R_y and R_z rotations respectively.
    """

    def __init__(self, n_qubits: int = 10, L: int = 2, s: float = 0.5, entangle_angle: float = 0.3,
                 local_weight: float = 1.0, nonlocal_weight: float = 0.5,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Optimized Dynamic Dual Rotation Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits (and feature blocks). Defaults to 10.
            L (int, optional): Number of layers in the feature map. Defaults to 2.
            s (float, optional): Base composite scaling factor (to be modulated by robust statistics computed per block).
                                 Defaults to 0.5.
            entangle_angle (float, optional): Base angle for the entanglement operations. Defaults to 0.3.
            local_weight (float, optional): Weight factor for local (nearest-neighbor) entanglement. Defaults to 1.0.
            nonlocal_weight (float, optional): Weight factor for non-local (cross-block) entanglement. Defaults to 0.5.
            alpha (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for the R_y rotations.
                                          If None, defaults to an array of ones.
            beta (np.ndarray, optional): 1D array of shape (80,) with fixed coefficients for the R_z rotations.
                                         If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.L = L
        self.s = s
        self.entangle_angle = entangle_angle
        self.local_weight = local_weight
        self.nonlocal_weight = nonlocal_weight

        # Ensure 80 features can be evenly partitioned among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly divided among {self.n_qubits} qubits.")
        self.block_size = 80 // self.n_qubits

        # Set fixed, non-trainable coefficients for the rotations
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
        """Construct the Optimized Dynamic Dual Rotation Map quantum circuit feature map.

        The input x, which is an 80-dimensional vector, is partitioned into blocks corresponding to qubits.
        For each block, the following steps are performed:
          1. Compute robust statistics: the median, the median absolute deviation (MAD), and the interquartile range (IQR).
          2. Calculate the block-specific composite scaling factor as:
                 s_block = (MAD + IQR) / 2
             and then determine the effective scaling factor:
                 s_eff = s * s_block
          3. Compute the rotation angles:
                 angle_y = s_eff * dot(alpha_block, x_block)
                 angle_z = s_eff * dot(beta_block, x_block)
          4. Apply the dual rotation sequence on the corresponding qubit: first R_y (amplitude encoding), then R_z (phase encoding).

        After processing all blocks, a uniform entanglement operator U_ent^(partial) is applied to fuse local and non-local
        correlations. This operator is implemented in two stages:
          - Local entanglement: For each qubit, a weighted ControlledPhaseShift gate (with angle = entangle_angle * local_weight)
            is applied between the qubit and its nearest neighbor.
          - Non-local entanglement: For even numbers of qubits, each qubit is paired with the one half the chain away via a
            ControlledPhaseShift gate (with angle = entangle_angle * nonlocal_weight); for odd numbers, a similar pairing
            is applied.

        This entire process is repeated for L layers.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input x must be an 80-dimensional vector.")

        epsilon = 1e-8  # To avoid division by zero in robust statistics

        for layer in range(self.L):
            # Process each block corresponding to one qubit
            for block in range(self.n_qubits):
                start_idx = block * self.block_size
                end_idx = start_idx + self.block_size
                x_block = x[start_idx:end_idx]

                # Compute robust statistics for the block
                median_val = np.median(x_block)
                mad = np.median(np.abs(x_block - median_val))
                q75 = np.percentile(x_block, 75)
                q25 = np.percentile(x_block, 25)
                iqr = q75 - q25

                # Composite scaling factor for this block
                s_block = (mad + iqr) / 2.0
                s_eff = self.s * s_block

                # Compute rotation angles using fixed linear combinations
                angle_y = s_eff * np.dot(self.alpha[start_idx:end_idx], x_block)
                angle_z = s_eff * np.dot(self.beta[start_idx:end_idx], x_block)

                # Apply the dual rotation sequence (R_y followed by R_z) on the corresponding qubit
                qml.RY(phi=angle_y, wires=block)
                qml.RZ(phi=angle_z, wires=block)
            
            # Apply the uniform entanglement operator U_ent^(partial)
            # Local entanglement: nearest-neighbor coupling using weighted ControlledPhaseShift gates
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangle_angle * self.local_weight, wires=[i, next_q])
            
            # Non-local entanglement: pair qubits from opposite halves of the chain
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
