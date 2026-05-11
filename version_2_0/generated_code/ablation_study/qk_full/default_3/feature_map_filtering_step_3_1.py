import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple


class H2MSFeatureMap(BaseFeatureMap):
    """H2MS: Hadamard-Scattered Multi-Scale Reuploading Map.

    A hardware-efficient, data-reuploading feature map with fixed, data-independent scramblers
    (H, CZ, RX(pi/2)) and strictly linear data angles. Multi-scale factors cycle across blocks
    to diversify spectra. The design scales with the number of qubits and does not depend on it.

    Args:
        n_qubits (int): number of qubits
        coverage (float, optional): nominal coverage multiplier C controlling number of blocks via
            B = ceil(C * 80 / (2Q)). Higher values increase reuploading depth. Defaults to 1.5.
        base_scale (float, optional): base factor f0 for multi-scale schedule. Defaults to 0.5.
        scale_ratio (float, optional): ratio r for geometric multi-scale schedule. Defaults to sqrt(2).
        scale_period (int, optional): period L for cycling the multi-scale schedule. Defaults to 3.
        alpha (float, optional): global coefficient for RY angles. Defaults to pi.
        beta (float, optional): global coefficient for RZ angles. Defaults to pi.
        seed (int, optional): seed controlling deterministic permutations/schedules. Defaults to 1337.

    Notes:
        - Input x is expected to be shape (80,) with values in [0, 1].
        - No trainable parameters are present; all angles are linear in x.
        - Entanglement uses a brickwork CZ pattern with alternating offsets and two global H layers per block.
    """

    def __init__(
        self,
        n_qubits: int,
        coverage: float = 1.5,
        base_scale: float = 0.5,
        scale_ratio: float = float(np.sqrt(2.0)),
        scale_period: int = 3,
        alpha: float = float(np.pi),
        beta: float = float(np.pi),
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage: float = float(coverage)
        self.base_scale: float = float(base_scale)
        self.scale_ratio: float = float(scale_ratio)
        self.scale_period: int = int(scale_period)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.seed: int = int(seed)

        # fixed dataset dimensionality (post-PCA)
        self._n_features: int = 80

        # compute number of blocks B for re-uploading
        self._n_blocks: int = int(
            math.ceil(self.coverage * self._n_features / (2 * max(1, self.n_qubits)))
        )
        if self._n_blocks < 1:
            self._n_blocks = 1

        # precompute multi-scale factors per block: s_b = f0 * r^{(b mod L)}
        self._scales: List[float] = [
            self.base_scale * (self.scale_ratio ** (b % self.scale_period))
            for b in range(self._n_blocks)
        ]

        # build deterministic feature schedules for RY (sigma) and RZ (tau)
        self._sigma, self._tau = self._build_feature_schedules()

    def _build_feature_schedules(self) -> Tuple[np.ndarray, np.ndarray]:
        """Construct Latin-rectangle-like schedules sigma (for RY) and tau (for RZ).

        Ensures near-uniform coverage across blocks, axes, and wires with deterministic offsets
        and coprime strides to spread features.
        """
        F = self._n_features
        Q = self.n_qubits
        B = self._n_blocks

        # coprime strides and offsets for coverage diversification
        hop_y = 7   # coprime with 80
        hop_z = 11  # coprime with 80
        off_stride = 13  # coprime with 80

        sigma = np.empty((B, Q), dtype=int)
        tau = np.empty((B, Q), dtype=int)

        for b in range(B):
            off_y = (b * off_stride) % F
            off_z = (off_y + (F // 2) + b) % F  # axis-disjoint and block-shifted
            for q in range(Q):
                sigma[b, q] = (off_y + q * hop_y) % F
                tau[b, q] = (off_z + q * hop_z) % F

        return sigma, tau

    def _apply_entangler(self, block_index: int) -> None:
        """Apply brickwork CZ pattern with alternating offsets (ring-style)."""
        Q = self.n_qubits
        if Q <= 1:
            return
        parity = block_index % 2
        # even pairs: (0,1),(2,3),..., and on odd parity shift by 1, closing the ring with (Q-1,0)
        start = parity
        for i in range(start, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        if parity == 1:
            # close the ring for odd layers
            qml.CZ(wires=[Q - 1, 0])

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the H2MS feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        B = self._n_blocks

        # loop over blocks: per-qubit encodings, then H, entangle, H
        for b in range(B):
            s_b = self._scales[b]
            # per-qubit linear encodings + fixed scrambler RX(pi/2)
            for q in range(Q):
                idx_y = int(self._sigma[b, q])
                idx_z = int(self._tau[b, q])
                # strictly linear data angles
                phi_ry = self.alpha * s_b * float(x[idx_y])
                phi_rz = self.beta * s_b * float(x[idx_z])

                # apply data-driven rotations then fixed RX(pi/2)
                qml.RY(phi=phi_ry, wires=q)
                qml.RZ(phi=phi_rz, wires=q)
                qml.RX(phi=np.pi / 2.0, wires=q)

            # Hadamard scattering - first diffusion layer
            for q in range(Q):
                qml.Hadamard(wires=q)

            # brickwork CZ entangler with alternating offsets
            self._apply_entangler(block_index=b)

            # Hadamard scattering - second diffusion layer
            for q in range(Q):
                qml.Hadamard(wires=q)
