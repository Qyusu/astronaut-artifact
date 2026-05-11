import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class ButterflyPackedDualAxisTriMixS(BaseFeatureMap):
    """Butterfly‑Packed Dual‑Axis TriMix‑S feature map (final refinement).

    Design summary:
    - Linear angles: each rotation angle is a linear functional of x via a fixed
      orthogonal 2‑sparse butterfly pre‑mix y = B x and constant per‑feature scales.
    - Skip‑upload: features are uploaded in blocks of width n_qubits, no pooling.
    - TriMix sequence per layer: A -> H -> B -> H -> C -> H.
      * A: XY ring expander across offsets S_A(ℓ)
      * B: XX brickwork (nearest‑neighbor, even/odd)
      * C: Alternating ZZ (even ℓ) and XX (odd ℓ) with per‑offset chirp; conjugated by small RX
    - Deterministic affine wire permutation per layer (logical packing), no measurements.

    Defaults target stability and accuracy for ~10‑qubit noiseless simulators.
    """

    def __init__(
        self,
        n_qubits: int,
        *,
        pass_repeats: int = 1,
        lambda_att: float = 0.93,
        gamma_0: float = float(np.pi / 10.0),
        theta_0: float = float(np.pi / 11.0),
        chi_0: float = 0.16,
        delta_chirp: float = 0.07,
        epsilon_z: float = 0.015,
        epsilon_r: float = 0.015,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.pass_repeats: int = max(1, int(pass_repeats))
        self.lambda_att: float = float(lambda_att)
        self.gamma_0: float = float(gamma_0)
        self.theta_0: float = float(theta_0)
        self.chi_0: float = float(chi_0)
        self.delta_chirp: float = float(delta_chirp)
        self.epsilon_z: float = float(epsilon_z)
        self.epsilon_r: float = float(epsilon_r)

        # deterministic constants
        self._a_cycle: Tuple[int, ...] = (1, 3, 5)
        self._phi_g: float = float((1.0 + np.sqrt(5.0)) / 2.0)
        self._c1: float = self._frac(np.sqrt(2.0))
        self._c2: float = self._frac(np.sqrt(3.0))
        self._prime_z: int = 257  # for Legendre micro-dither (Z)
        self._prime_r: int = 509  # for Legendre micro-dither (R)

    # ---------------------- deterministic helpers ----------------------
    @staticmethod
    def _frac(x: float) -> float:
        return float(x - math.floor(x))

    @staticmethod
    def _thue_morse(n: int) -> int:
        # parity of set bits: 0 -> +1, 1 -> -1
        return 1 if (n.bit_count() & 1) == 0 else -1

    def _perm_indices(self, W: int, ell: int) -> List[int]:
        # affine permutation pi_ell(t) = (a*t + b) mod W
        a = self._a_cycle[(ell - 1) % len(self._a_cycle)]
        b = (ell - 1) % max(1, W)
        return [int((a * t + b) % W) for t in range(W)]

    def _s_k(self, k: int, W: int) -> float:
        k_eff = max(1, int(k))
        return float(np.sqrt(k_eff / max(1, W)))

    def _angles_for_layer(self, ell: int, k: int, W: int) -> Tuple[float, float]:
        lam_pow = self.lambda_att ** (ell - 1)
        scale = self._s_k(k, W)
        theta_l = self.theta_0 * lam_pow * scale
        gamma_l = self.gamma_0 * lam_pow * scale
        return theta_l, gamma_l

    def _offsets_A(self, W: int, ell: int) -> List[int]:
        # XY ring offsets; occasional larger reach
        offs = [1] if W >= 2 else []
        if W >= 3:
            offs.append(2)
        if W >= 6 and (ell % 3 == 0):
            offs.append(3)
        return offs

    def _offsets_C(self, W: int, ell: int) -> List[int]:
        offs = [1] if W >= 2 else []
        if W >= 4 and (ell % 2 == 0):
            offs.append(3)
        return offs

    # ---------------------- feature-space linear preprocessing ----------------------
    def _legendre_sign(self, f: int, p: int) -> int:
        a = f % p
        if a == 0:
            return 1
        ls = pow(a, (p - 1) // 2, p)
        if ls == 1:
            return 1
        if ls == p - 1:
            return -1
        return 1

    def _alpha_beta(self, f_idx: np.ndarray, pass_is_x: bool) -> Tuple[np.ndarray, np.ndarray]:
        # per-feature fixed scales (irrational based)
        frac = np.vectorize(self._frac)
        if pass_is_x:
            alpha = (np.pi / 2.0) * (0.8 + 0.4 * frac(f_idx * np.sqrt(2.0)))
            beta = (np.pi) * (0.8 + 0.4 * frac(f_idx * np.sqrt(3.0)))
        else:
            alpha = (np.pi / np.sqrt(2.0)) * (0.8 + 0.4 * frac(f_idx * np.sqrt(5.0)))
            beta = (np.pi / np.sqrt(3.0)) * (0.8 + 0.4 * frac(f_idx * np.sqrt(7.0)))
        return alpha.astype(float), beta.astype(float)

    def _micro_dither(self, f_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s_z = np.array([self._legendre_sign(int(f), self._prime_z) for f in f_idx], dtype=float)
        s_r = np.array([self._legendre_sign(int(f), self._prime_r) for f in f_idx], dtype=float)
        return s_z, s_r

    def _butterfly_premix(self, x: np.ndarray) -> np.ndarray:
        # One-stage 2-sparse orthogonal butterfly with Thue–Morse signs
        F = int(x.shape[0])
        y = np.array(x, dtype=float, copy=True)
        for u in range(0, F - 1, 2):
            v = u + 1
            sigma = self._thue_morse(u)
            a = (y[u] + sigma * y[v]) / np.sqrt(2.0)
            b = (y[u] - sigma * y[v]) / np.sqrt(2.0)
            y[u], y[v] = a, b
        return y

    # ----------------------------- circuit primitives -----------------------------
    def _apply_H_layer(self) -> None:
        for j in range(self.n_qubits):
            qml.Hadamard(wires=j)

    def _apply_A(self, ell: int, theta_l: float, order: List[int]) -> None:
        W = self.n_qubits
        offs = self._offsets_A(W, ell)
        used = set()
        for s in offs:
            for j in range(W):
                a = order[j]
                b = order[(j + s) % W]
                if a == b:
                    continue
                key = (min(a, b), max(a, b))
                if key in used:
                    continue
                used.add(key)
                qml.IsingXY(phi=theta_l, wires=[a, b])

    def _apply_B(self, theta_l: float, order: List[int]) -> None:
        W = self.n_qubits
        phi_b = float(theta_l / self._phi_g)
        # even brickwork
        for j in range(0, W - 1, 2):
            a = order[j]
            b = order[j + 1]
            qml.IsingXX(phi=phi_b, wires=[a, b])
        # odd brickwork
        for j in range(1, W - 1, 2):
            a = order[j]
            b = order[j + 1]
            qml.IsingXX(phi=phi_b, wires=[a, b])

    def _apply_C(self, ell: int, gamma_l: float, order: List[int]) -> None:
        W = self.n_qubits
        # small RX conjugation
        for j in range(W):
            chi_j = self.chi_0 * 2.0 * np.pi * self._frac(j / self._phi_g)
            qml.RX(phi=chi_j, wires=order[j])
        offs = self._offsets_C(W, ell)
        used = set()
        for s in offs:
            b_cls = 1.0 if (s % 2 == 0) else (1.0 / np.sqrt(2.0))
            h = 2.0 * self._frac(s * self._c1 + ell * self._c2) - 1.0
            if ell % 2 == 0:
                phi_s = 2.0 * gamma_l * b_cls * (1.0 + self.delta_chirp * h)
            else:
                phi_s = (2.0 * gamma_l / self._phi_g) * b_cls * (1.0 + self.delta_chirp * h)
            for j in range(W):
                a = order[j]
                b = order[(j + s) % W]
                if a == b:
                    continue
                key = (min(a, b), max(a, b))
                if key in used:
                    continue
                used.add(key)
                if ell % 2 == 0:
                    qml.IsingZZ(phi=float(phi_s), wires=[a, b])
                else:
                    qml.IsingXX(phi=float(phi_s), wires=[a, b])
        # undo RX
        for j in range(W):
            chi_j = self.chi_0 * 2.0 * np.pi * self._frac(j / self._phi_g)
            qml.RX(phi=-chi_j, wires=order[j])

    def _embed_slice(self, y: np.ndarray, f_start: int, f_end: int, pass_is_x: bool, order: List[int]) -> None:
        # linear upload: per-wire single feature, no pooling. Global normalization S = sqrt(F)
        F = int(y.shape[0])
        S = math.sqrt(max(1, F))
        if f_start >= F:
            return
        idx = np.arange(f_start, f_end, dtype=int)
        alpha, beta = self._alpha_beta(idx, pass_is_x=pass_is_x)
        s_z, s_r = self._micro_dither(idx)
        for t, f in enumerate(idx):
            wire = order[t] if t < self.n_qubits else None
            if wire is None:
                break
            y_f = float(y[f] / S)
            phi_z = float(beta[t] * (1.0 + self.epsilon_z * s_z[t]) * y_f)
            phi_a = float(alpha[t] * (1.0 + self.epsilon_r * s_r[t]) * y_f)
            qml.RZ(phi=phi_z, wires=wire)
            if pass_is_x:
                qml.RX(phi=phi_a, wires=wire)
            else:
                qml.RY(phi=phi_a, wires=wire)

    def _tri_mix_block(self, ell: int, k_active: int) -> None:
        W = self.n_qubits
        order = self._perm_indices(W, ell)
        theta_l, gamma_l = self._angles_for_layer(ell=ell, k=k_active, W=W)
        # A -> H -> B -> H -> C -> H
        self._apply_A(ell=ell, theta_l=theta_l, order=order)
        self._apply_H_layer()
        self._apply_B(theta_l=theta_l, order=order)
        self._apply_H_layer()
        self._apply_C(ell=ell, gamma_l=gamma_l, order=order)
        self._apply_H_layer()

    # ------------------------------- public API ----------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Butterfly‑Packed Dual‑Axis TriMix‑S feature map.
        The input data is a sample compressed to 80 dimensions in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        F = int(x.shape[0])
        W = self.n_qubits
        # fixed orthogonal 2‑sparse pre‑mix (linear)
        y = self._butterfly_premix(x)
        # layers needed to upload all features once per pass
        L_upload = int(math.ceil(F / max(1, W)))

        for _ in range(self.pass_repeats):
            # Pass X (RX)
            for ell in range(1, L_upload + 1):
                order = self._perm_indices(W, ell)
                f_start = (ell - 1) * W
                f_end = min(ell * W, F)
                k_active = max(0, f_end - f_start)
                self._embed_slice(y=y, f_start=f_start, f_end=f_end, pass_is_x=True, order=order)
                self._tri_mix_block(ell=ell, k_active=k_active)
            # Pass Y (RY)
            for ell in range(1, L_upload + 1):
                order = self._perm_indices(W, ell)
                f_start = (ell - 1) * W
                f_end = min(ell * W, F)
                k_active = max(0, f_end - f_start)
                self._embed_slice(y=y, f_start=f_start, f_end=f_end, pass_is_x=False, order=order)
                self._tri_mix_block(ell=ell, k_active=k_active)
