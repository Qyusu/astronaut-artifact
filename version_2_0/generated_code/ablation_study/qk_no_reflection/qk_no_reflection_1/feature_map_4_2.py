import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from math import gcd


class SPARROWFlipFeatureMap(BaseFeatureMap):
    """SPARROW‑Flip: Sparse Pairwise Anti‑commuting Re‑uploads with Reordered Passes
    and Only Non‑Z scaling.

    Depth-L data re-uploading feature map with pass-order flipping per layer, deterministic
    sign dithering, sparse perfect-match pair interactions, alternating entangling mixers,
    Hadamard basis changes, and co-prime wire permutations. Independent of qubit count.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers. Defaults to 7.
    """

    # Fixed constants
    F_DIM: int = 80

    # Upload constants
    alpha_A: float = math.pi / 2.0
    beta_A: float = math.pi
    alpha_B: float = math.pi / math.sqrt(2.0)
    beta_B: float = math.pi / math.sqrt(3.0)
    gamma: float = math.pi / 6.0
    epsilon: float = 1.0 / 8.0

    # XY brickwork angle
    theta_XY: float = math.pi / 4.0

    # Feature strides (co-prime to 80)
    stride_A: int = 13
    stride_B: int = 29

    # Incommensurate scaling cycle r_ell (applied only to RX/RY and J)
    _phi_const: float = (1.0 + math.sqrt(5.0)) / 2.0
    r_cycle: tuple = (
        1.0,
        1.0 / math.sqrt(2.0),
        1.0 / _phi_const,
        1.0 / math.sqrt(3.0),
    )

    def __init__(self, n_qubits: int, n_layers: int = 7) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)

        # Deterministic RNGs for sign patterns
        seed_base: int = 691
        self._rng_LZA = np.random.RandomState(seed_base + 11)
        self._rng_LZB = np.random.RandomState(seed_base + 13)
        self._rng_MXA = np.random.RandomState(seed_base + 17)
        self._rng_MYB = np.random.RandomState(seed_base + 19)
        self._rng_suv = np.random.RandomState(seed_base + 101)
        self._rng_tuv = np.random.RandomState(seed_base + 103)

        # Sign tables for dithering: shape (L, 80), entries in {+1, -1}
        self.LZ_A = self._gen_sign_table(self._rng_LZA)
        self.LZ_B = self._gen_sign_table(self._rng_LZB)
        self.MX_A = self._gen_sign_table(self._rng_MXA)
        self.MY_B = self._gen_sign_table(self._rng_MYB)

        # Pair sign codes per layer and pair index
        self.n_pairs: int = self.n_qubits // 2
        if self.n_pairs > 0:
            self.S_uv = self._gen_pair_signs(self._rng_suv)
            self.T_uv = self._gen_pair_signs(self._rng_tuv)
        else:
            self.S_uv = np.zeros((self.n_layers, 0), dtype=int)
            self.T_uv = np.zeros((self.n_layers, 0), dtype=int)

        # Co-prime permutation steps per layer
        self.perm_steps = self._gen_perm_steps()

        # Circulant CZ-expander shifts (degree-3)
        self.expander_shifts = self._gen_expander_shifts(degree=3)

    # ---------- utilities ----------
    def _gen_sign_table(self, rng: np.random.RandomState) -> np.ndarray:
        vals = rng.randint(low=0, high=2, size=(self.n_layers, self.F_DIM))
        return np.where(vals == 0, -1, 1).astype(int)

    def _gen_pair_signs(self, rng: np.random.RandomState) -> np.ndarray:
        vals = rng.randint(low=0, high=2, size=(self.n_layers, self.n_pairs))
        return np.where(vals == 0, -1, 1).astype(int)

    def _gen_perm_steps(self) -> list:
        candidates = [3, 5, 7, 9, 11, 13, 17, 19]
        steps = [c for c in candidates if gcd(self.n_qubits, c) == 1]
        if not steps:
            steps = [1]
        return [steps[i % len(steps)] for i in range(self.n_layers)]

    def _gen_expander_shifts(self, degree: int = 3) -> list:
        n = self.n_qubits
        if n <= 1:
            return []
        shifts = []
        k = 1
        while len(shifts) < degree and k < 2 * n:
            if (k % n) != 0 and (k % 2 == 1):
                modk = k % n
                if modk not in [s % n for s in shifts]:
                    shifts.append(k)
            k += 1
        if not shifts:
            shifts = [1]
        return shifts

    def _layer_offsets(self, layer: int) -> tuple:
        off_A = (17 * layer) % self.F_DIM
        off_B = (31 * layer + 7) % self.F_DIM
        return off_A, off_B

    def _sigma_cycle(self, layer1: int) -> int:
        # 2:1 difference-biased schedule: −, −, +, repeat (1-based layer index)
        idx = (layer1 - 1) % 3
        return -1 if idx in (0, 1) else 1

    def _apply_cz_expander(self, order: list) -> None:
        n = len(order)
        if n < 2:
            return
        seen = set()
        for k in self.expander_shifts:
            for j in range(n):
                u = order[j]
                v = order[(j + k) % n]
                a, b = (u, v) if u <= v else (v, u)
                if a == b or (a, b) in seen:
                    continue
                seen.add((a, b))
                qml.CZ(wires=[a, b])

    def _apply_xy_brickwork(self, order: list, theta: float) -> None:
        n = len(order)
        if n < 2:
            return
        for j in range(0, n - 1, 2):
            u = order[j]
            v = order[j + 1]
            qml.IsingXX(phi=theta, wires=[u, v])
            qml.IsingYY(phi=theta, wires=[u, v])
        for j in range(1, n - 1, 2):
            u = order[j]
            v = order[j + 1]
            qml.IsingXX(phi=theta, wires=[u, v])
            qml.IsingYY(phi=theta, wires=[u, v])

    # ---------- passes ----------
    def _pass_A(self, x: np.ndarray, order: list, layer: int, r_l: float, off_A: int) -> list:
        n = len(order)
        F = self.F_DIM
        f_idx = [0] * n
        for j in range(n):
            f = (off_A + j * self.stride_A) % F
            w = order[j]
            f_idx[j] = f
            phi_z = (self.beta_A + self.epsilon * self.LZ_A[layer, f]) * float(x[f])
            phi_x = (r_l * self.alpha_A + self.epsilon * self.MX_A[layer, f]) * float(x[f])
            qml.RZ(phi=phi_z, wires=w)
            qml.RX(phi=phi_x, wires=w)
        return f_idx

    def _pass_B(self, x: np.ndarray, order: list, layer: int, r_l: float, off_B: int) -> list:
        n = len(order)
        F = self.F_DIM
        f_idx = [0] * n
        for j in range(n):
            f = (off_B + j * self.stride_B) % F
            w = order[j]
            f_idx[j] = f
            phi_z = (self.beta_B + self.epsilon * self.LZ_B[layer, f]) * float(x[f])
            phi_y = (r_l * self.alpha_B + self.epsilon * self.MY_B[layer, f]) * float(x[f])
            qml.RZ(phi=phi_z, wires=w)
            qml.RY(phi=phi_y, wires=w)
        return f_idx

    # ---------- pair injection ----------
    def _pair_injection(self, order: list, layer: int, r_l: float, sigma_l: int, f_idx_for_J: list, x: np.ndarray) -> None:
        # Axis selection: ensure anti-commutation with latest non-Z uploads
        # odd (1-based): latest is RX -> use ZZ on both wires
        # even: latest is RY -> alternate between XX and ZX across pairs
        layer1 = layer + 1
        even_layer = (layer1 % 2 == 0)
        for m in range(self.n_pairs):
            u = order[2 * m]
            v = order[2 * m + 1]
            fu = f_idx_for_J[2 * m]
            fv = f_idx_for_J[2 * m + 1]
            s_uv = int(self.S_uv[layer, m])
            t_uv = int(self.T_uv[layer, m])
            angle = self.gamma * r_l * (s_uv * float(x[fu]) + sigma_l * t_uv * float(x[fv]))

            if not even_layer:
                # odd layer -> ZZ
                qml.IsingZZ(phi=angle, wires=[u, v])
            else:
                # even layer -> alternate XX and ZX deterministically
                if (m % 2) == 0:
                    qml.IsingXX(phi=angle, wires=[u, v])
                else:
                    # ZX via H on v around ZZ
                    qml.Hadamard(wires=v)
                    qml.IsingZZ(phi=angle, wires=[u, v])
                    qml.Hadamard(wires=v)

    # ---------- main feature map ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the SPARROW‑Flip feature map.

        The input data is a sample compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        if n == 0:
            return
        x = np.asarray(x).reshape(-1)
        order = list(range(n))

        for l in range(self.n_layers):
            r_l = self.r_cycle[l % len(self.r_cycle)]
            sigma_l = self._sigma_cycle(layer1=l + 1)
            off_A, off_B = self._layer_offsets(layer=l)

            # Pass ordering flip: odd layer (1-based) -> A then J then B; even -> B then J then A
            if ((l + 1) % 2) == 1:
                fA = self._pass_A(x=x, order=order, layer=l, r_l=r_l, off_A=off_A)
                self._pair_injection(order=order, layer=l, r_l=r_l, sigma_l=sigma_l, f_idx_for_J=fA, x=x)
                _ = self._pass_B(x=x, order=order, layer=l, r_l=r_l, off_B=off_B)
            else:
                fB = self._pass_B(x=x, order=order, layer=l, r_l=r_l, off_B=off_B)
                self._pair_injection(order=order, layer=l, r_l=r_l, sigma_l=sigma_l, f_idx_for_J=fB, x=x)
                _ = self._pass_A(x=x, order=order, layer=l, r_l=r_l, off_A=off_A)

            # Mixers
            if ((l + 1) % 2) == 1:
                self._apply_cz_expander(order=order)
            else:
                self._apply_xy_brickwork(order=order, theta=self.theta_XY)

            # Basis change
            for w in order:
                qml.Hadamard(wires=w)

            # Co-prime wire permutation
            if n > 1:
                step = int(self.perm_steps[l]) % n
                if step != 0:
                    order = [order[(j - step) % n] for j in range(n)]
