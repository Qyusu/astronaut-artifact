import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class ButterflyPackedTriMixLitePP(BaseFeatureMap):
    """Butterfly‑Packed TriMix‑Lite++ feature map (Bidirectional Drift + Per‑Offset Chirp).

    This map follows the A -> H -> B -> H -> C -> H TriMix layout with:
      - linear embedding (two passes: X, Y)
      - deterministic affine permutations per layer
      - CZ expander (A), XY brickwork (B), RX-conjugated ZZ with chirp (C)
      - optional BPS-assisted mode restricting most couplings within blocks

    Defaults target good stability/accuracy on ~10-qubit noiseless simulators.
    All schedules are deterministic and input-independent; all data dependence
    is linear in x.
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        # depth/structure
        pass_repeats: int = 1,
        bps_mode: bool = False,
        block_size: int = 8,
        inter_period: int = 3,
        # angle schedule
        lambda_att: float = 0.92,
        gamma_0: float = float(np.pi / 12.0),
        theta_0: float = float(np.pi / 13.0),
        chi_0: float = 0.17,
        drift_amp: float = 0.06,
        # chirp/dither
        delta_chirp: float = 0.05,
        epsilon_dither: float = 0.08,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.pass_repeats: int = max(1, int(pass_repeats))
        self.bps_mode: bool = bool(bps_mode)
        self.block_size: int = max(2, int(block_size))
        self.inter_period: int = max(1, int(inter_period))

        self.lambda_att: float = float(lambda_att)
        self.gamma_0: float = float(gamma_0)
        self.theta_0: float = float(theta_0)
        self.chi_0: float = float(chi_0)
        self.drift_amp: float = float(drift_amp)

        self.delta_chirp: float = float(delta_chirp)
        self.epsilon_dither: float = float(epsilon_dither)

        # constants for schedules (deterministic)
        self._a_cycle: Tuple[int, ...] = (1, 3, 5)
        self._r_cycle: Tuple[int, ...] = (1, 2, 4, 7)
        self._sqrt2: float = float(np.sqrt(2.0))
        self._sqrt3: float = float(np.sqrt(3.0))
        self._sqrt5: float = float(np.sqrt(5.0))
        self._sqrt7: float = float(np.sqrt(7.0))
        self._phi_g: float = float((1.0 + np.sqrt(5.0)) / 2.0)
        self._c1: float = self._frac(np.sqrt(2.0))
        self._c2: float = self._frac(np.sqrt(3.0))

        # sanitize block size vs. n_qubits
        if self.block_size > self.n_qubits:
            self.block_size = self.n_qubits

    # ---------------------- helpers (deterministic schedules) ----------------------
    @staticmethod
    def _frac(x: float) -> float:
        return float(x - math.floor(x))

    def _perm_indices(self, W: int, ell: int) -> List[int]:
        # affine permutation pi_ell(t) = (a*t + b) mod W
        a = self._a_cycle[(ell - 1) % len(self._a_cycle)]
        b = (ell - 1) % max(1, W)
        return [int((a * t + b) % W) for t in range(W)]

    def _parity_sign(self, u: int, v: int, ell: int) -> int:
        r = self._r_cycle[(ell - 1) % len(self._r_cycle)]
        val = (u ^ v ^ r)
        # (-1)^{bitparity}
        return -1 if (val.bit_count() & 1) else 1

    def _within_block(self, i: int, j: int) -> bool:
        if not self.bps_mode:
            return True
        b = self.block_size
        return (i // b) == (j // b)

    def _inter_block_link(self, ell: int) -> bool:
        return self.bps_mode and (ell % self.inter_period == 0)

    def _s_k(self, k: int, W: int) -> float:
        k_eff = max(1, int(k))
        return float(np.sqrt(k_eff / max(1, W)))

    def _angles_for_layer(self, ell: int, k: int, W: int, pass_is_x: bool) -> Tuple[float, float]:
        # attenuation and bidirectional drift
        base_scale = self._s_k(k, W)
        lam_pow = self.lambda_att ** (ell - 1)
        drift_dir = 1.0 if pass_is_x else -1.0
        drift = 1.0 + self.drift_amp * (1.0 if (ell % 2 == 1) else -1.0) * drift_dir
        theta = self.theta_0 * lam_pow * base_scale * drift
        gamma = self.gamma_0 * lam_pow * base_scale * drift
        return theta, gamma

    def _offsets_A(self, W: int, ell: int) -> List[int]:
        # primary within-block offsets; sparse inter-block on schedule
        base = [1, 2] if W >= 3 else [1]
        if not self.bps_mode:
            # allow occasional larger reach cyclically
            if W >= 6 and ell % 3 == 0:
                base = base + [3]
            return base
        # BPS mode: within-block offsets only by default
        if self._inter_block_link(ell) and self.block_size < W:
            # one inter-block ring hop
            return base + [self.block_size]
        return base

    def _offsets_C(self, W: int, ell: int) -> List[int]:
        base = [1] if W >= 2 else []
        if W >= 4 and (ell % 2 == 0):
            base = base + [3]
        if not self.bps_mode:
            return base
        if self._inter_block_link(ell) and self.block_size < W:
            return base + [self.block_size]
        return base

    # per-feature fixed scales (deterministic, non-trainable)
    def _alpha_beta(self, f_idx: np.ndarray, pass_is_x: bool) -> Tuple[np.ndarray, np.ndarray]:
        frac = self._frac
        if pass_is_x:
            alpha = (np.pi / 2.0) * (0.8 + 0.4 * np.vectorize(lambda t: frac(t * self._sqrt2))(f_idx))
            beta = (np.pi) * (0.8 + 0.4 * np.vectorize(lambda t: frac(t * self._sqrt3))(f_idx))
        else:
            alpha = (np.pi / np.sqrt(2.0)) * (0.8 + 0.4 * np.vectorize(lambda t: frac(t * self._sqrt5))(f_idx))
            beta = (np.pi / np.sqrt(3.0)) * (0.8 + 0.4 * np.vectorize(lambda t: frac(t * self._sqrt7))(f_idx))
        return alpha.astype(float), beta.astype(float)

    def _signs_dither(self, f_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # deterministic ±1 sequences based on simple hashing of index
        def sgn_z(f: int) -> int:
            # LCG-like hash parity
            return 1 if (((f * 1103515245 + 12345) >> 16) & 1) == 0 else -1

        def sgn_r(f: int) -> int:
            return 1 if (((f * 2654435761) >> 16) & 1) == 0 else -1

        v_sgn_z = np.vectorize(sgn_z)(f_idx).astype(float)
        v_sgn_r = np.vectorize(sgn_r)(f_idx).astype(float)
        return v_sgn_z, v_sgn_r

    # ----------------------------- core circuit parts -----------------------------
    def _embed_slice(self, x: np.ndarray, f_start: int, f_end: int, pass_is_x: bool) -> None:
        # linear preprocessing: fixed global normalization S = sqrt(F)
        F = int(x.shape[0])
        S = math.sqrt(max(1, F))
        if f_start >= F:
            return
        idx = np.arange(f_start, f_end, dtype=int)
        y = (x[idx] / S).astype(float)
        alpha, beta = self._alpha_beta(idx, pass_is_x=pass_is_x)
        s_z, s_r = self._signs_dither(idx)
        # aggregate angles across features (commuting rotations, linear in x)
        phi_z = float(np.dot(beta * (1.0 + self.epsilon_dither * s_z), y))
        phi_a = float(np.dot(alpha * (1.0 + self.epsilon_dither * s_r), y))
        # apply same aggregate on all wires (SI-PQC style, linear)
        for j in range(self.n_qubits):
            qml.RZ(phi=phi_z, wires=j)
            if pass_is_x:
                qml.RX(phi=phi_a, wires=j)
            else:
                qml.RY(phi=phi_a, wires=j)

    def _apply_H_layer(self) -> None:
        for j in range(self.n_qubits):
            qml.Hadamard(wires=j)

    def _apply_A(self, ell: int, order: List[int]) -> None:
        W = self.n_qubits
        offs = self._offsets_A(W, ell)
        used = set()
        for s in offs:
            for j in range(W):
                u = j
                v = (j + s) % W
                i = order[u]
                k = order[v]
                if not self._within_block(i, k):
                    continue
                key = (min(i, k), max(i, k))
                if key in used or i == k:
                    continue
                used.add(key)
                qml.CZ(wires=[i, k])

    def _apply_B(self, theta_l: float, order: List[int]) -> None:
        W = self.n_qubits
        # even brickwork
        for j in range(0, W - 1, 2):
            i = order[j]
            k = order[j + 1]
            if self._within_block(i, k):
                qml.IsingXY(phi=theta_l, wires=[i, k])
        # odd brickwork
        for j in range(1, W - 1, 2):
            i = order[j]
            k = order[j + 1]
            if self._within_block(i, k):
                qml.IsingXY(phi=theta_l, wires=[i, k])

    def _apply_C(self, ell: int, gamma_l: float, order: List[int]) -> None:
        W = self.n_qubits
        # RX conjugation
        for j in range(W):
            chi_j = self.chi_0 * 2.0 * np.pi * self._frac(j / self._phi_g)
            qml.RX(phi=chi_j, wires=order[j])
        # ZZ with chirp over offsets
        offs = self._offsets_C(W, ell)
        used = set()
        for s in offs:
            # edge class
            b_class = 1.0 if (s % 2 == 0) else (1.0 / np.sqrt(2.0))
            h = 2.0 * self._frac(s * self._c1 + ell * self._c2) - 1.0
            phi_s = 2.0 * gamma_l * b_class * (1.0 + self.delta_chirp * h)
            for j in range(W):
                u = j
                v = (j + s) % W
                i = order[u]
                k = order[v]
                if not self._within_block(i, k):
                    continue
                key = (min(i, k), max(i, k))
                if key in used or i == k:
                    continue
                used.add(key)
                sigma = self._parity_sign(u, v, ell)
                qml.PauliRot(theta=float(sigma * phi_s), pauli_word="ZZ", wires=[i, k])
        # undo RX
        for j in range(W):
            chi_j = self.chi_0 * 2.0 * np.pi * self._frac(j / self._phi_g)
            qml.RX(phi=-chi_j, wires=order[j])

    def _tri_mix_block(self, ell: int, k_active: int, pass_is_x: bool) -> None:
        W = self.n_qubits
        order = self._perm_indices(W, ell)
        theta_l, gamma_l = self._angles_for_layer(ell, k_active, W, pass_is_x=pass_is_x)
        # A -> H -> B -> H -> C -> H
        self._apply_A(ell, order)
        self._apply_H_layer()
        self._apply_B(theta_l, order)
        self._apply_H_layer()
        self._apply_C(ell, gamma_l, order)
        self._apply_H_layer()

    # ------------------------------- public API ----------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Butterfly-Packed TriMix-Lite++ feature map.

        Args:
            x (np.ndarray): input data shape is (80,). Values assumed in [0, 1].
        """
        F = int(x.shape[0])
        W = self.n_qubits
        # minimal uploads to cover features per pass
        L_upload = int(math.ceil(F / max(1, W)))
        # two passes: X then Y
        for rep in range(self.pass_repeats):
            # Pass X
            for ell in range(1, L_upload + 1):
                f_start = (ell - 1) * W
                f_end = min(ell * W, F)
                k_active = max(0, f_end - f_start)
                self._embed_slice(x=x, f_start=f_start, f_end=f_end, pass_is_x=True)
                self._tri_mix_block(ell=ell, k_active=k_active, pass_is_x=True)
            # Pass Y
            for ell in range(1, L_upload + 1):
                f_start = (ell - 1) * W
                f_end = min(ell * W, F)
                k_active = max(0, f_end - f_start)
                self._embed_slice(x=x, f_start=f_start, f_end=f_end, pass_is_x=False)
                self._tri_mix_block(ell=ell, k_active=k_active, pass_is_x=False)
