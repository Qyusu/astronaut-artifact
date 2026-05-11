import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, pi, sqrt
from typing import Optional, Sequence


class RRAXMHISLCGGammav13(BaseFeatureMap):
    """RR-AXM-HIS-LCG-γ v13 feature map.

    Canonical HIS feature map with:
    - Fisher–Yates (seeded) static permutation π_static
    - LCG-based index shifts and role rotation
    - Whitened optional preprocessing hooks (μ, σ)
    - Linear palettes (r_b, s_b scale, per-qubit magnitude mask M^S)
    - Parity gadget diffuser H⊗Q – E'_b – H⊗Q with optional booster
    - Compute–uncompute parity injection U_M† RZ U_M

    Args:
        n_qubits (int): number of qubits.
        depth_coeff (float, optional): controls block count B≈ceil(depth_coeff*F/(3Q)). Default 2.0.
        gamma (float, optional): global encoding strength (frozen). Default 0.30.
        kappa (float, optional): axis scaling (fixed). Default π/2.
        role_rot_period (int, optional): period for (σ,τ,τ2) role rotation. Default 3.
        base_perm_seed (int, optional): RNG seed for π_static Fisher–Yates. Default 424242.
        booster_every (int, optional): apply booster every K blocks (K>0). Default 5.
        booster_type (str, optional): 'xx' (IsingXX) or 'cz_brick'. Default 'cz_brick'.
        mu (np.ndarray|None, optional): per-feature mean for whitening; if None, no centering. Default None.
        sigma (np.ndarray|None, optional): per-feature std for whitening; if None, no scaling. Default None.
        kept_indices (Sequence[int]|None, optional): deterministic subset of features to keep. Default None.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_coeff: float = 2.0,
        gamma: float = 0.30,
        kappa: float = pi / 2,
        role_rot_period: int = 3,
        base_perm_seed: int = 424242,
        booster_every: int = 5,
        booster_type: str = "cz_brick",
        mu: Optional[np.ndarray] = None,
        sigma: Optional[np.ndarray] = None,
        kept_indices: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth_coeff: float = float(depth_coeff)
        self.gamma: float = float(gamma)
        self.kappa: float = float(kappa)
        self.role_rot_period: int = int(role_rot_period)
        self.base_perm_seed: int = int(base_perm_seed)
        self.booster_every: int = int(booster_every)
        self.booster_type: str = str(booster_type)

        # optional preprocessing artifacts
        self.mu: Optional[np.ndarray] = None if mu is None else np.asarray(mu, dtype=float)
        self.sigma: Optional[np.ndarray] = None if sigma is None else np.asarray(sigma, dtype=float)
        self.kept_indices: Optional[np.ndarray] = None if kept_indices is None else np.asarray(kept_indices, dtype=int)

    # ----------------------------- helpers -----------------------------
    def _active_wires(self, F: int) -> np.ndarray:
        # Use min(n_qubits, F) active wires. Extra qubits (if any) remain idle.
        return np.arange(min(self.n_qubits, F), dtype=int)

    def _perm_static(self, F: int) -> np.ndarray:
        # Fisher–Yates via seeded Generator for reproducible bijection of length F
        rng = np.random.Generator(np.random.PCG64(self.base_perm_seed))
        return rng.permutation(F)

    def _ring_cz(self, wires: np.ndarray) -> None:
        m = len(wires)
        if m < 2:
            return
        for i in range(m):
            qml.CZ(wires=[int(wires[i]), int(wires[(i + 1) % m])])

    def _brick_cz(self, wires: np.ndarray, offset: int = 0) -> None:
        # CZ on disjoint nearest-neighbor pairs with an offset (0 or 1)
        m = len(wires)
        start = offset % 2
        for i in range(start, m - 1, 2):
            qml.CZ(wires=[int(wires[i]), int(wires[i + 1])])

    def _apply_diffuser(self, wires: np.ndarray, b: int) -> None:
        # H – E'_b – H with optional booster appended inside E'
        for w in wires:
            qml.Hadamard(wires=int(w))
        # base parity gadget: CZ ring
        self._ring_cz(wires=wires)
        # optional booster
        if self.booster_every > 0 and ((b + 1) % self.booster_every == 0):
            if self.booster_type.lower() == "xx":
                # Two brick layers of IsingXX(pi/2)
                for i in range(0, len(wires) - 1, 2):
                    qml.IsingXX(phi=pi / 2, wires=[int(wires[i]), int(wires[i + 1])])
                for i in range(1, len(wires) - 1, 2):
                    qml.IsingXX(phi=pi / 2, wires=[int(wires[i]), int(wires[i + 1])])
            else:
                # CZ brick variant (lightweight booster)
                self._brick_cz(wires=wires, offset=0)
                self._brick_cz(wires=wires, offset=1)
        for w in wires:
            qml.Hadamard(wires=int(w))

    def _UM(self, wires: np.ndarray, b: int) -> None:
        # Self-inverse mixing: two brick layers of CNOT with alternating offset
        off0 = b % 2
        off1 = (b + 1) % 2
        for i in range(off0, len(wires) - 1, 2):
            qml.CNOT(wires=[int(wires[i]), int(wires[i + 1])])
        for i in range(off1, len(wires) - 1, 2):
            qml.CNOT(wires=[int(wires[i]), int(wires[i + 1])])

    # --------------------------- main circuit --------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float)
        # deterministic feature subset if provided
        if self.kept_indices is not None:
            x = x[self.kept_indices]
        F = int(x.shape[0])
        if F == 0:
            return

        # Optional whitening using provided μ, σ (training-only artifacts in full pipeline)
        if self.mu is not None and self.sigma is not None and len(self.mu) == F and len(self.sigma) == F:
            sigma_safe = np.where(np.abs(self.sigma) < 1e-12, 1.0, self.sigma)
            xw = (x - self.mu) / sigma_safe
        else:
            xw = x

        wires = self._active_wires(F=F)
        Q = len(wires)
        if Q == 0:
            return

        # Block count
        B = int(ceil(self.depth_coeff * F / (3 * Q)))
        B = max(B, 1)

        # Static permutation and LCG seeds (all modulo F)
        pi_static = self._perm_static(F=F)
        d1 = 13 % F
        d2 = 29 % F
        scr_shift = 17 % F  # scrambler shift index (0..F-1)

        # Palettes
        r_set = np.array([1.0, 1.5, 2.0, 2.5], dtype=float)
        s_block_set = np.array([1.0, 1.5, 2.0], dtype=float)
        ms_set = np.array([1.0, 1.0 / sqrt(2.0), 1.0 / sqrt(3.0)], dtype=float)

        for b in range(B):
            # Per-block scalars
            r_b = r_set[(37 * b + 11) % 4]
            s_mag_b = s_block_set[(19 * b + 7) % 3]
            # scrambler shift value for this block
            s_shift_b = scr_shift

            # Deterministic offsets
            o_b = (11 * b) % F

            # Role rotation mapping
            rot = b % max(1, self.role_rot_period)

            # Uploads on all active wires
            for qi, w in enumerate(wires):
                # base index families
                sigma_i = (o_b + 7 * qi) % F
                tau_i = (sigma_i + d1) % F
                tau2_i = (sigma_i + d2) % F

                # role rotation
                if rot == 0:
                    idx_1_base, idx_2_base, idx_3_base = sigma_i, tau_i, tau2_i
                elif rot == 1:
                    idx_1_base, idx_2_base, idx_3_base = tau_i, tau2_i, sigma_i
                else:
                    idx_1_base, idx_2_base, idx_3_base = tau2_i, sigma_i, tau_i

                # final permutation + shift
                def idx_final(i_base: int) -> int:
                    return int((pi_static[i_base] + s_shift_b) % F)

                j1 = idx_final(idx_1_base)
                j2 = idx_final(idx_2_base)
                j3 = idx_final(idx_3_base)

                # per-qubit magnitude mask
                ms = ms_set[(qi + 2 * b) % 3]
                common = self.kappa * self.gamma * r_b * s_mag_b * ms

                # Axis diversity (checkerboard): RX if even, else RY
                theta_amp = common * float(xw[j1])
                if ((b + qi) % 2) == 0:
                    qml.RX(phi=theta_amp, wires=int(w))
                else:
                    qml.RY(phi=theta_amp, wires=int(w))

                phi1 = common * float(xw[j2])
                qml.RZ(phi=phi1, wires=int(w))

            # Diffuser with optional booster
            self._apply_diffuser(wires=wires, b=b)

            # Compute–uncompute parity injection using U_M (self-inverse here)
            self._UM(wires=wires, b=b)
            for qi, w in enumerate(wires):
                sigma_i = (o_b + 7 * qi) % F
                tau_i = (sigma_i + d1) % F
                tau2_i = (sigma_i + d2) % F
                if rot == 0:
                    _, _, idx_3_base = sigma_i, tau_i, tau2_i
                elif rot == 1:
                    _, _, idx_3_base = tau_i, tau2_i, sigma_i
                else:
                    _, _, idx_3_base = tau2_i, sigma_i, tau_i
                j3 = int((pi_static[idx_3_base] + s_shift_b) % F)
                ms = ms_set[(qi + 2 * b) % 3]
                common = self.kappa * self.gamma * r_b * s_mag_b * ms
                phi2 = common * float(xw[j3])
                qml.RZ(phi=phi2, wires=int(w))
            self._UM(wires=wires, b=b)

            # advance LCG streams
            d1 = (21 * d1 + 1) % F
            d2 = (41 * d2 + 1) % F
            scr_shift = (53 * scr_shift + 7) % F

        # Extra device wires (if any) are left idle intentionally.
