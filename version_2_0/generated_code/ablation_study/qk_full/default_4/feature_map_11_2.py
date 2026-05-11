import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil


class SLDAXProPolarPPAltMasksCanonicalLatinRobustify(BaseFeatureMap):
    """SL-DAX-ProPolar++-AltMasks-CanonicalLatin+Robustify feature map.

    Deterministic, dataset-agnostic implementation of the SL-DAX design with:
    - Canonical 80-slot logical rows (V: DCT-II, W: DST-II as ProPolar++ surrogate)
    - Collision-free Latin scheduling with axis offsets
    - Low-correlation mask families (Rudin–Shapiro and Walsh) with layer shifts
    - Percentile-based scaling via a closed-form 99th-percentile surrogate
    - OOD linear rescaling to avoid phase wrapping

    Args:
        n_qubits (int): device qubit count (Q). Uses r = min(Q, 80) wires.
        n_layers (int | None): number of reupload layers. If None, L = ceil(80 / r). Defaults to None.
        ent_phi (float): ZZ entangler angle (PennyLane's IsingZZ parameter). Defaults to np.pi / 2.
        mixer_phi (float): mixer angle for RX/RY mixers. Defaults to np.pi / 4.
        offset_z (int): Z-axis per-qubit cyclic offset (mod 80). Defaults to 3.
        offset_y (int): Y-axis per-qubit cyclic offset (mod 80). Defaults to 7.
        mask_shift_z (int): layer shift increment for Z-mask. Defaults to 13.
        mask_shift_y (int): layer shift increment for Y-mask. Defaults to 21.
        target_p_z (float): target 99th-percentile magnitude for Z-axis inner products. Defaults to 0.217.
        target_p_y (float): target 99th-percentile magnitude for Y-axis inner products. Defaults to 0.455.
        gamma_ood (float): OOD safety factor for linear rescale. Defaults to 1.05.

    Notes:
        - Input x must have shape (80,), values in [0, 1]. Internally centered to [-0.5, 0.5].
        - Angles are strictly linear functions of x (no trainable parameters here).
        - No measurements are applied.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int | None = None,
        ent_phi: float = np.pi / 2,
        mixer_phi: float = np.pi / 4,
        offset_z: int = 3,
        offset_y: int = 7,
        mask_shift_z: int = 13,
        mask_shift_y: int = 21,
        target_p_z: float = 0.217,
        target_p_y: float = 0.455,
        gamma_ood: float = 1.05,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self._logical_dim: int = 80
        self.r: int = int(min(self.n_qubits, self._logical_dim))
        self.n_layers: int = int(ceil(self._logical_dim / self.r)) if n_layers is None else int(n_layers)
        self.ent_phi: float = float(ent_phi)
        self.mixer_phi: float = float(mixer_phi)
        self.offset_z: int = int(offset_z) % self._logical_dim
        self.offset_y: int = int(offset_y) % self._logical_dim
        self.mask_shift_z: int = int(mask_shift_z) % self._logical_dim
        self.mask_shift_y: int = int(mask_shift_y) % self._logical_dim
        self.target_p_z: float = float(target_p_z)
        self.target_p_y: float = float(target_p_y)
        self.gamma_ood: float = float(gamma_ood)

        # Precompute orthonormal codebooks on 80 logical slots
        self._V80: np.ndarray = self._orthonormal_dct(self._logical_dim)  # Y-axis
        self._W80: np.ndarray = self._orthonormal_dst(self._logical_dim)  # Z-axis (complement)

        # Percentile-based per-row scalings using CLT surrogate for x_c with Var=1/12
        # 99th percentile of |N(0, sigma^2)| has z_{0.995} ≈ 2.576, sigma = sqrt(1/12)
        p99_surrogate: float = float(np.sqrt(1.0 / 12.0) * 2.576)
        self._alpha_y: np.ndarray = np.minimum(1.0, self.target_p_y / p99_surrogate) * np.ones(self._logical_dim)
        self._alpha_z: np.ndarray = np.minimum(1.0, self.target_p_z / p99_surrogate) * np.ones(self._logical_dim)

        # Masks: Rudin–Shapiro (Z) and Walsh (Y) base sequences, then layer-shifted
        self._mask_base_Z: np.ndarray = self._rudin_shapiro(128)[: self._logical_dim].astype(float)
        self._mask_base_Y: np.ndarray = self._walsh_column(128, col=7)[: self._logical_dim].astype(float)

        # Build collision-free Latin schedules for indices on 80 logical slots
        self._I_Z, self._I_Y = self._build_schedules(
            r=self.r,
            L=self.n_layers,
            offset_z=self.offset_z,
            offset_y=self.offset_y,
            modN=self._logical_dim,
        )

    # ---------------------- math utilities ----------------------
    @staticmethod
    def _orthonormal_dct(n: int) -> np.ndarray:
        k = np.arange(n, dtype=float).reshape(-1, 1)
        t = (np.arange(n, dtype=float) + 0.5).reshape(1, -1)
        M = np.cos(np.pi / n * (k @ t))
        M[0, :] *= np.sqrt(1.0 / n)
        if n > 1:
            M[1:, :] *= np.sqrt(2.0 / n)
        return M

    @staticmethod
    def _orthonormal_dst(n: int) -> np.ndarray:
        k = (np.arange(1, n + 1, dtype=float)).reshape(-1, 1)
        t = (np.arange(1, n + 1, dtype=float)).reshape(1, -1)
        M = np.sin(np.pi / (n + 1.0) * (k @ t))
        M *= np.sqrt(2.0 / (n + 1.0))
        return M

    @staticmethod
    def _rudin_shapiro(n: int) -> np.ndarray:
        # a(i) = (-1)^{# of overlapping '11' blocks in binary(i)}
        out = np.empty(n, dtype=int)
        for i in range(n):
            x = i
            cnt = 0
            while x:
                if (x & 3) == 3:
                    cnt ^= 1  # parity
                x >>= 1
            out[i] = 1 if cnt == 0 else -1
        return out

    @staticmethod
    def _walsh_column(n: int, col: int = 1) -> np.ndarray:
        # Build Sylvester-Hadamard of size n (power of two) and return a column
        def hadamard(k: int) -> np.ndarray:
            H = np.array([[1.0]], dtype=float)
            while H.shape[0] < k:
                H = np.block([[H, H], [H, -H]])
            return H
        H = hadamard(n)
        col = int(col) % n
        v = H[:, col]
        return v / np.sqrt(n)

    @staticmethod
    def _build_schedules(r: int, L: int, offset_z: int, offset_y: int, modN: int = 80):
        # Latin base i(ell,q) = (q*L + ell) mod N, then add per-qubit offsets and resolve collisions
        I_Z = np.zeros((L, r), dtype=int)
        I_Y = np.zeros((L, r), dtype=int)
        for ell in range(L):
            for q in range(r):
                base = (q * L + ell) % modN
                iz = (base + (q * offset_z) % modN) % modN
                iy = (base + (q * offset_y) % modN) % modN
                if iz == iy:
                    # deterministic collision fix: nudge Y by +1 (mod N)
                    iy = (iy + 1) % modN
                I_Z[ell, q] = iz
                I_Y[ell, q] = iy
        return I_Z, I_Y

    def _mask_for_layer(self, base: np.ndarray, shift: int, ell: int) -> np.ndarray:
        s = (shift * ell) % base.size
        return np.roll(base, s)

    # ---------------------- feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map on r=min(Q,80) qubits.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if self.r <= 0 or self.n_layers <= 0:
            return

        # shape and centering
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._logical_dim:
            # deterministic pad/trim to 80 with 0.5 (neutral in centering)
            if x.size < self._logical_dim:
                x = np.concatenate([x, 0.5 * np.ones(self._logical_dim - x.size)])
            else:
                x = x[: self._logical_dim]
        x_c = x - 0.5

        # OOD linear rescale guard using codebook projections (mask-invariant in magnitude)
        Vy = self._V80 @ x_c
        Wz = self._W80 @ x_c
        m_x = max(np.max(np.abs(self._alpha_y * Vy)), np.max(np.abs(self._alpha_z * Wz)))
        p_star = max(self.target_p_y, self.target_p_z)
        if m_x > self.gamma_ood * p_star and m_x > 0:
            x_c = x_c * ((self.gamma_ood * p_star) / m_x)

        wires = list(range(self.r))

        for ell in range(self.n_layers):
            # per-layer masks (length 80) with deterministic shifts
            mZ = self._mask_for_layer(self._mask_base_Z, self.mask_shift_z, ell).astype(float)
            mY = self._mask_for_layer(self._mask_base_Y, self.mask_shift_y, ell).astype(float)

            # Initial superposition as in skeleton
            for q in wires:
                qml.Hadamard(wires=q)

            # axis encodings
            for q in range(self.r):
                idxZ = int(self._I_Z[ell, q])
                idxY = int(self._I_Y[ell, q])

                # masked, scaled linear functionals
                theta_z = 2.0 * np.pi * float(self._alpha_z[idxZ] * np.dot(self._W80[idxZ] * mZ, x_c))
                theta_y = 1.0 * np.pi * float(self._alpha_y[idxY] * np.dot(self._V80[idxY] * mY, x_c))

                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # ring ZZ entanglers
            if self.r >= 2:
                for q in range(self.r):
                    q_next = (q + 1) % self.r
                    qml.IsingZZ(phi=self.ent_phi, wires=[q, q_next])

            # mixers (even ell: RX, odd ell: RY)
            if ell % 2 == 0:
                for q in wires:
                    qml.RX(phi=self.mixer_phi, wires=q)
            else:
                for q in wires:
                    qml.RY(phi=self.mixer_phi, wires=q)
