import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from math import sqrt, pi
from typing import List, Tuple


class SoftMatchConjugatedTriMixFeatureMap(BaseFeatureMap):
    """SoftMatch‑Conjugated TriMix (Walecki Pairing, Adaptive Mixers, Irrational Uploads).

    Deterministic, Q-agnostic feature map with:
    - Two-pass linear data upload (X/RY) with irrational per-feature scales and micro-dither,
    - Walecki 1-factorization matchings for A/B/C mixers (pair-disjoint per layer),
    - A: CZ layer (Clifford), B: IsingXY bricks with attenuated angles, C: conjugated IsingZZ via RX(chi),
    - H interleaving and affine permutations per block,
    - Angle caps and smoothed attenuation to stabilize kernel conditioning.
    """

    def __init__(
        self,
        n_qubits: int,
        theta0: float = float(np.pi / 10.0),
        gamma0: float = float(np.pi / 14.0),
        lambda_att: float = 0.90,
        theta_max: float = float(np.pi / 6.0),
        gamma_max: float = float(np.pi / 6.0),
        alpha_cap: float = 1.20,
        beta_cap: float = 1.20,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            theta0 (float, optional): base XY entangler angle. Defaults to pi/10.
            gamma0 (float, optional): base ZZ entangler angle (pre-IsingZZ convention). Defaults to pi/14.
            lambda_att (float, optional): geometric attenuation per depth for both XY/ZZ. Defaults to 0.90.
            theta_max (float, optional): hard cap for XY angles. Defaults to pi/6.
            gamma_max (float, optional): hard cap for ZZ angles. Defaults to pi/6.
            alpha_cap (float, optional): cap for RX/RY upload angle magnitude at |x̂|=1. Defaults to 1.2.
            beta_cap (float, optional): cap for RZ upload angle magnitude at |x̂|=1. Defaults to 1.2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.lambda_att: float = float(lambda_att)
        self.theta_max: float = float(theta_max)
        self.gamma_max: float = float(gamma_max)
        self.alpha_cap: float = float(alpha_cap)
        self.beta_cap: float = float(beta_cap)

        # fixed design constants (not exposed as hyperparameters)
        self._eps_micro: float = 1.0 / 8.0  # Legendre-style micro-dither amplitude
        self._kappa_smooth: float = 1.0     # s(k) = sqrt((k+kappa)/(Q+kappa))
        self._phi_golden: float = (1.0 + sqrt(5.0)) / 2.0
        self._alpha_bar_X: float = float(np.pi / 3.5)
        self._beta_bar_X: float = float(np.pi / 1.5)
        self._alpha_bar_Y: float = float(np.pi / 4.0)
        self._beta_bar_Y: float = float(np.pi / np.sqrt(3.0))

        # Precompute per-wire conjugation phases chi_j
        self._chi_per_wire: List[float] = [self._chi_j(j) for j in range(self.n_qubits)]

        # Walecki 1-factorization matchings for current Q
        self._matchings: List[List[Tuple[int, int]]] = self._walecki_matchings(self.n_qubits)
        self._T: int = len(self._matchings) if self._matchings is not None else 0

        # Matching offsets: Δ_XY = 1, Δ_ZZ co-prime with T and ~T/2
        self._delta_xy: int = 1 if self._T > 0 else 0
        self._delta_zz: int = self._choose_delta_zz(self._T)

        # Affine permutation parameters (deterministic LCG fallback)
        self._perm_a: int = self._choose_affine_a(self.n_qubits)
        self._perm_b0: int = 1  # step per layer

    # ------------------------ helper utilities ------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    def _chi_j(self, j: int) -> float:
        # χ_j = 2π · frac(j/φ)
        return float(2.0 * np.pi * self._frac(j / self._phi_golden))

    @staticmethod
    def _pair(a: int, b: int) -> Tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def _walecki_matchings(self, Q: int) -> List[List[Tuple[int, int]]]:
        # Round-robin (circle) method with dummy for odd Q; yields T rounds
        if Q <= 1:
            return [[]]
        odd = (Q % 2 == 1)
        N = Q + 1 if odd else Q
        dummy = N - 1 if odd else None
        nodes = list(range(N))
        T = N - 1
        matchings: List[List[Tuple[int, int]]] = []
        for _r in range(T):
            pairs: List[Tuple[int, int]] = []
            half = N // 2
            for i in range(half):
                u = nodes[i]
                v = nodes[N - 1 - i]
                if odd and (u == dummy or v == dummy):
                    continue
                if u < Q and v < Q and u != v:
                    pairs.append(self._pair(u, v))
            matchings.append(pairs)
            # rotate all but first
            nodes = [nodes[0]] + [nodes[-1]] + nodes[1:-1]
        return matchings

    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    def _choose_delta_zz(self, T: int) -> int:
        if T <= 2:
            return 1
        start = max(2, T // 2)
        for d in range(start, T):
            if self._gcd(d, T) == 1:
                return d
        for d in range(2, T):
            if self._gcd(d, T) == 1:
                return d
        return 1

    def _choose_affine_a(self, Q: int) -> int:
        if Q <= 1:
            return 1
        for a in [3, 5, 7, 9, 11, 13, 17]:
            if math.gcd(a, Q) == 1:
                return a
        # fallback
        return 1

    def _perm_layer(self, layer_idx: int, Q: int) -> List[int]:
        if Q <= 1:
            return [0]
        a = self._perm_a
        b = (self._perm_b0 * layer_idx) % Q
        return [int((a * j + b) % Q) for j in range(Q)]

    def _apply_all_H(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _apply_A_mixer(self, pairs: List[Tuple[int, int]]) -> None:
        for (i, j) in pairs:
            qml.CZ(wires=[i, j])

    def _apply_B_mixer(self, pairs: List[Tuple[int, int]], theta_layer: float) -> None:
        for (i, j) in pairs:
            qml.IsingXY(phi=theta_layer, wires=[i, j])

    def _apply_C_mixer(self, pairs: List[Tuple[int, int]], gamma_layer: float) -> None:
        # U_chi
        for w in range(self.n_qubits):
            qml.RX(phi=self._chi_per_wire[w], wires=w)
        # ZZ on selected pairs
        phi = 2.0 * gamma_layer  # IsingZZ(phi) == exp(-i phi/2 Z.Z) -> phi = 2*gamma
        for (i, j) in pairs:
            qml.IsingZZ(phi=phi, wires=[i, j])
        # U_chi^
        for w in range(self.n_qubits):
            qml.RX(phi=-self._chi_per_wire[w], wires=w)

    def _micro_dither(self, f: int, kind: str = "z") -> float:
        base = sqrt(11.0) if kind == "z" else sqrt(13.0)
        val = self._frac((f + 1) * base)
        return 1.0 if val >= 0.5 else -1.0

    def _upload_layer(self, pass_kind: str, layer_idx: int, xhat: np.ndarray) -> None:
        Q = self.n_qubits
        F = int(xhat.size)
        for j in range(Q):
            f = (layer_idx - 1) * Q + j
            if f >= F:
                continue
            fp1 = f + 1
            c_f = self._frac(fp1 * sqrt(2.0))
            d_f = self._frac(fp1 * sqrt(3.0))
            e_f = self._frac(fp1 * sqrt(5.0))
            g_f = self._frac(fp1 * sqrt(7.0))
            # base constants
            if pass_kind == "X":
                alpha_base = self._alpha_bar_X * (0.8 + 0.4 * c_f)
                beta_base = self._beta_bar_X * (0.8 + 0.4 * d_f)
            else:
                alpha_base = self._alpha_bar_Y * (0.8 + 0.4 * e_f)
                beta_base = self._beta_bar_Y * (0.8 + 0.4 * g_f)
            # micro-dither (cap-aware)
            alpha_const = min(alpha_base, self.alpha_cap / (1.0 + self._eps_micro)) * (
                1.0 + self._eps_micro * self._micro_dither(f, kind="r")
            )
            beta_const = min(beta_base, self.beta_cap / (1.0 + self._eps_micro)) * (
                1.0 + self._eps_micro * self._micro_dither(f, kind="z")
            )
            rz = float(beta_const * float(xhat[f]))
            ra = float(alpha_const * float(xhat[f]))
            # embedding
            qml.RZ(phi=rz, wires=j)
            if pass_kind == "X":
                qml.RX(phi=ra, wires=j)
            else:
                qml.RY(phi=ra, wires=j)
            # scrambler
            if (j % 2) == 0:
                qml.S(wires=j)
            else:
                qml.T(wires=j)

    # ------------------------- main circuit -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return
        F = int(x.size)
        if F == 0:
            return

        # Deterministic affine normalization to [-1, 1], assuming upstream x in [0,1].
        x_clipped = np.clip(x.astype(float), 0.0, 1.0)
        xhat = 2.0 * x_clipped - 1.0

        # number of layers per pass
        Lx = int(np.ceil(F / max(1, Q)))
        Ly = int(np.ceil(F / max(1, Q)))

        T = self._T if self._T > 0 else 1

        def active_k(layer_idx: int) -> int:
            start = (layer_idx - 1) * Q
            remaining = max(0, F - start)
            return int(min(Q, remaining))

        def s_smooth(k: int) -> float:
            return math.sqrt((k + self._kappa_smooth) / (Q + self._kappa_smooth))

        # Pass X
        for l in range(1, Lx + 1):
            t_idx = (l - 1) % T
            pairs_A = self._matchings[t_idx] if T > 0 else []
            pairs_B = self._matchings[(t_idx + self._delta_xy) % T] if T > 0 else []
            pairs_C = self._matchings[(t_idx + self._delta_zz) % T] if T > 0 else []

            # data upload
            self._upload_layer(pass_kind="X", layer_idx=l, xhat=xhat)
            # A mixer (Clifford)
            self._apply_A_mixer(pairs_A)
            self._apply_all_H()
            # B mixer with attenuation and caps
            k_eff = active_k(l)
            theta_l = min(self.theta_max, self.theta0 * (self.lambda_att ** (l - 1)) * s_smooth(k_eff))
            self._apply_B_mixer(pairs_B, theta_l)
            self._apply_all_H()
            # C mixer (conjugated ZZ)
            gamma_l = min(self.gamma_max, self.gamma0 * (self.lambda_att ** (l - 1)) * s_smooth(k_eff))
            self._apply_C_mixer(pairs_C, gamma_l)
            self._apply_all_H()
            # permutation
            if Q >= 2:
                perm = self._perm_layer(layer_idx=l, Q=Q)
                qml.Permute(permutation=perm, wires=list(range(Q)))

        # Pass Y
        for l in range(1, Ly + 1):
            t_idx = (Lx + l - 1) % T
            pairs_A = self._matchings[t_idx] if T > 0 else []
            pairs_B = self._matchings[(t_idx + self._delta_xy) % T] if T > 0 else []
            pairs_C = self._matchings[(t_idx + self._delta_zz) % T] if T > 0 else []

            # data upload
            self._upload_layer(pass_kind="Y", layer_idx=l, xhat=xhat)
            # A mixer (Clifford)
            self._apply_A_mixer(pairs_A)
            self._apply_all_H()
            # B mixer with attenuation and caps
            k_eff = active_k(l)
            theta_l = min(self.theta_max, self.theta0 * (self.lambda_att ** (l - 1)) * s_smooth(k_eff))
            self._apply_B_mixer(pairs_B, theta_l)
            self._apply_all_H()
            # C mixer (conjugated ZZ)
            gamma_l = min(self.gamma_max, self.gamma0 * (self.lambda_att ** (l - 1)) * s_smooth(k_eff))
            self._apply_C_mixer(pairs_C, gamma_l)
            self._apply_all_H()
            # permutation
            if Q >= 2:
                perm = self._perm_layer(layer_idx=(Lx + l), Q=Q)
                qml.Permute(permutation=perm, wires=list(range(Q)))
