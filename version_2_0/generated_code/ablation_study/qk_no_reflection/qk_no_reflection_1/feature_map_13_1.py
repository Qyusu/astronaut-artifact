import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import sqrt
from typing import List, Tuple


class PHI4EchoXYGateFeatureMap(BaseFeatureMap):
    """PHI-4Echo-XYGate feature map.

    Implements: Pair-Phased 4-Sector J with XY-Gated Zero-Mean Echo and Layer-Varying Strides.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of layers (depth). Defaults to 8.
        gamma (float, optional): base two-qubit interaction scale for J. Defaults to np.pi/6.
    """

    def __init__(self, n_qubits: int, layers: int = 8, gamma: float = np.pi / 6) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.gamma: float = float(gamma)

        # Constants (set as fixed values per design)
        self._dim_features: int = 80
        self._seed: int = 0xC0FFEE

        # Pass A constants
        self._beta_A: float = np.pi
        self._alpha_A: float = np.pi / 2
        # Pass B constants
        self._beta_B: float = np.pi / sqrt(3)
        self._alpha_B: float = np.pi / sqrt(2)

        # Dithering and chirps
        self._eps: float = 1.0 / 8.0
        self._kappa_L: float = 1.0 / 16.0
        self._kappa_F: float = 1.0 / 16.0
        self._P_L: int = 97
        self._P_F: int = 89
        self._cL: int = 5
        self._aF: int = 7

        # Echo params
        self._mu: float = np.pi / 12.0

        # J micro-chirps and modulation
        self._eta_micro: float = 1.0 / 12.0
        self._kappa_J: float = 1.0 / 20.0
        self._P_J: int = 149
        self._a_J: int = 23
        self._b_J: int = 31
        self._c_J: int = 13

        # Layer scaling r_l for RX/RY and J (non-Z-only scaling)
        phi = (1.0 + sqrt(5.0)) / 2.0
        self._r_seq: List[float] = [1.0, 1.0 / sqrt(2.0), 1.0 / phi, 1.0 / sqrt(3.0)]

        # Feature strides per pass (co-prime to 80)
        self._sA_cycle: List[int] = [7, 11, 13, 17]
        self._sB_cycle: List[int] = [9, 19, 21, 29]

        # Offsets per layer (co-prime stride ensures coverage; offsets simply shift)
        # LCG-style offsets chosen to be co-prime to 80.
        self._oA_step: int = 13
        self._oA_base: int = 3
        self._oB_step: int = 17
        self._oB_base: int = 5

        # XY two-tone mixer angles
        self._xy_tones: Tuple[float, float] = (np.pi / 4.0, np.pi / 6.0)

    # ---------------------- hashing and utilities ----------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _splitmix64(self, x: int) -> int:
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = x
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        z ^= (z >> 31)
        return z & 0xFFFFFFFFFFFFFFFF

    def _hash64(self, *vals: int) -> int:
        h = self._seed & 0xFFFFFFFFFFFFFFFF
        for v in vals:
            h = self._splitmix64(h ^ (int(v) * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF))
        return h

    def _legendre_sign(self, key: int) -> int:
        # Legendre pseudo sign over a large prime
        p = 2147483647  # 2^31 - 1 (Mersenne prime)
        a = int(self._hash64(key)) % p
        if a == 0:
            return 1
        t = pow(a, (p - 1) // 2, p)
        return 1 if t == 1 else -1

    def _lfsr_sign(self, key: int) -> int:
        # Fast LFSR-like sign (use xorshift32 behavior)
        x = (self._hash64(key) & 0xFFFFFFFF) | 1
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17)
        x ^= (x << 5) & 0xFFFFFFFF
        return 1 if (x & 1) == 1 else -1

    def _pair_bit(self, u: int, v: int, layer: int) -> int:
        k = self._hash64(min(u, v), max(u, v), layer)
        return int((k >> 1) & 1)

    def _sigma_layer(self, layer: int) -> int:
        # M-sequence-like layer sign
        return self._lfsr_sign(0xA5A5_0000 ^ layer)

    # ---------------------- feature indexing and chirps ----------------------
    def _stride_A(self, layer: int) -> int:
        return self._sA_cycle[layer % len(self._sA_cycle)]

    def _stride_B(self, layer: int) -> int:
        return self._sB_cycle[layer % len(self._sB_cycle)]

    def _offset_A(self, layer: int) -> int:
        return (self._oA_base + layer * self._oA_step) % self._dim_features

    def _offset_B(self, layer: int) -> int:
        return (self._oB_base + layer * self._oB_step) % self._dim_features

    def _f_A(self, layer: int, j: int) -> int:
        return (self._offset_A(layer) + j * self._stride_A(layer)) % self._dim_features

    def _f_B(self, layer: int, j: int) -> int:
        return (self._offset_B(layer) + j * self._stride_B(layer)) % self._dim_features

    def _chi(self, layer: int, feat_idx: int) -> float:
        term_L = 1.0 + self._kappa_L * np.cos(2 * np.pi * self._cL * layer / self._P_L)
        term_F = 1.0 + self._kappa_F * np.cos(2 * np.pi * self._aF * feat_idx / self._P_F)
        return term_L * term_F

    def _r_layer(self, layer: int) -> float:
        return self._r_seq[layer % len(self._r_seq)]

    # ---------------------- mixers ----------------------
    def _cz_expander(self, wmap: List[int]) -> None:
        # degree≈3 circulant CZ expander
        n = self.n_qubits
        used = set()
        if n <= 1:
            return
        shifts = [1, 3, 5]
        if n < 6:
            shifts = [k for k in [1, 2, 3] if k < n]
        for j in range(n):
            for k in shifts:
                u = wmap[j]
                v = wmap[(j + k) % n]
                if u == v:
                    continue
                pair = (min(u, v), max(u, v))
                if pair in used:
                    continue
                used.add(pair)
                qml.CZ(wires=[u, v])

    def _xy_brickwork(self, layer: int, wmap: List[int]) -> None:
        # two sublayers: even bonds then odd bonds (ring wrap for even n)
        n = self.n_qubits
        if n <= 1:
            return
        pairs_even = [(i, i + 1) for i in range(0, n - 1, 2)]
        pairs_odd = [(i, i + 1) for i in range(1, n - 1, 2)]
        if n % 2 == 0:
            pairs_odd.append((n - 1, 0))
        for (plist) in (pairs_even, pairs_odd):
            for u, v in plist:
                tone_idx = int(self._hash64(u, v, layer) & 1)
                theta = self._xy_tones[tone_idx]
                qml.IsingXY(phi=theta, wires=[wmap[u], wmap[v]])

    # ---------------------- perfect matching schedule ----------------------
    def _coprime(self, a: int, b: int) -> bool:
        return self._gcd(a, b) == 1

    def _choose_g(self) -> int:
        # choose generator candidate g co-prime to n
        n = self.n_qubits
        for g in [2, 3, 5, 7, 9, 11, 13, 17, 19, 23]:
            if g < n and self._coprime(g, n):
                return g
        # fallback
        for g in range(2, max(3, n)):
            if self._coprime(g, n):
                return g
        return 1

    def _choose_r(self) -> int:
        # choose r co-prime to n
        n = self.n_qubits
        for r in [3, 5, 7, 9, 11, 13, 17, 19, 23]:
            if r < n and self._coprime(r, n):
                return r
        for r in range(1, max(2, n)):
            if self._coprime(r, n):
                return r
        return 1

    def _matching_pairs(self, layer: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2:
            return []
        g = self._choose_g()
        r = self._choose_r()
        delta = pow(g, layer, n) % n
        rho = (1 + layer * r) % n  # rho_0=1
        pairs = []
        for k in range(n // 2):
            u = (rho + (2 * k) * delta) % n
            v = (rho + (2 * k + 1) * delta) % n
            if u == v:
                continue
            pairs.append((u, v))
        return pairs

    # ---------------------- sectoring and J construction ----------------------
    def _phi_uv(self, u: int, v: int) -> int:
        return int(self._hash64(min(u, v), max(u, v)) % 4)

    def _sector_raw(self, u: int, v: int, layer: int) -> str:
        s4 = ("ZZ", "ZX", "XX", "ZY")
        idx = (layer + self._phi_uv(u, v)) % 4
        return s4[idx]

    def _orientation_AtoB(self, u: int, v: int, layer: int) -> bool:
        # True if A->B, else B->A
        return ((layer + self._phi_uv(u, v)) % 2) == 0

    def _correct_sector(self, sector: str, mixerA_is_XY: bool, u: int, v: int, layer: int) -> str:
        # Minimal corrections to ensure anti-commutation with latest RX from Pass A
        b = self._pair_bit(u, v, layer)
        if sector == "ZZ":
            return "ZZ"
        if sector == "ZY":
            return "ZY"
        if sector == "ZX":
            # convert X to Y in presence of either mixer to anti-commute with RX
            return "ZY"
        if sector == "XX":
            if mixerA_is_XY:
                # keep one Z after XY: map XX -> YZ or ZY via b
                return "YZ" if b == 0 else "ZY"
            else:
                # after CZ: flip exactly one X to Y: XY or YX via b
                return "XY" if b == 0 else "YX"
        return sector

    def _paulirot(self, theta: float, word: str, wires: List[int]) -> None:
        qml.PauliRot(theta=theta, pauli_word=word, wires=wires)

    # ---------------------- Passes A and B ----------------------
    def _pass_A(self, x: np.ndarray, layer: int, wmap: List[int]) -> None:
        r_l = self._r_layer(layer)
        for j in range(self.n_qubits):
            f = self._f_A(layer, j)
            xj = float(x[f])
            # hybrid dither
            Lz_sign = self._legendre_sign((layer << 16) ^ (j << 8) ^ f)
            Mx_sign = self._lfsr_sign((layer << 20) ^ (j << 4) ^ f)
            chi = self._chi(layer, f)
            rz_phi = (self._beta_A + self._eps * Lz_sign) * xj
            rx_phi = (self._alpha_A * r_l * chi + self._eps * Mx_sign) * xj
            qml.RZ(phi=rz_phi, wires=wmap[j])
            qml.RX(phi=rx_phi, wires=wmap[j])

    def _pass_B(self, x: np.ndarray, layer: int, wmap: List[int]) -> None:
        r_l = self._r_layer(layer)
        for j in range(self.n_qubits):
            f = self._f_B(layer, j)
            xj = float(x[f])
            Lz_sign = self._legendre_sign(0x55AA0000 ^ (layer << 12) ^ (j << 6) ^ f)
            My_sign = self._lfsr_sign(0xDEAD0000 ^ (layer << 10) ^ (j << 5) ^ f)
            chi = self._chi(layer, f)
            rz_phi = (self._beta_B + self._eps * Lz_sign) * xj
            ry_phi = (self._alpha_B * r_l * chi + self._eps * My_sign) * xj
            qml.RZ(phi=rz_phi, wires=wmap[j])
            qml.RY(phi=ry_phi, wires=wmap[j])

    # ---------------------- Echo and J ----------------------
    def _echo_pre(self, x: np.ndarray, layer: int, wmap: List[int], eta: int) -> None:
        if eta == 0:
            return
        for j in range(self.n_qubits):
            f = self._f_A(layer, j)
            phi = float(eta * self._mu * x[f])
            qml.RZ(phi=phi, wires=wmap[j])

    def _echo_post(self, x: np.ndarray, layer: int, wmap: List[int], eta: int) -> None:
        if eta == 0:
            return
        for j in range(self.n_qubits):
            f = self._f_B(layer, j)
            phi = float(-eta * self._mu * x[f])
            qml.RZ(phi=phi, wires=wmap[j])

    def _J_layer(self, x: np.ndarray, layer: int, wmap: List[int], mixerA_is_XY: bool) -> None:
        r_l = self._r_layer(layer)
        sigma_l = self._sigma_layer(layer)
        pairs = self._matching_pairs(layer)
        for (u, v) in pairs:
            raw = self._sector_raw(u, v, layer)
            word = self._correct_sector(raw, mixerA_is_XY, u, v, layer)
            # orientation and features
            AtoB = self._orientation_AtoB(u, v, layer)
            if AtoB:
                f_src = self._f_A(layer, u)
                f_dst = self._f_B(layer, v)
            else:
                f_src = self._f_B(layer, u)
                f_dst = self._f_A(layer, v)
            x_src = float(x[f_src])
            x_dst = float(x[f_dst])
            # micro-chirp and pair-feature chirp
            g_state = int(self._hash64(u, v, layer) % 3)
            g_micro = 1.0 if g_state == 0 else (1.0 - self._eta_micro if g_state == 1 else 1.0 + self._eta_micro)
            hJ = 1.0 + self._kappa_J * np.cos(
                2 * np.pi * (self._a_J * f_src + self._b_J * f_dst + self._c_J * layer) / self._P_J
            )
            s_uv = self._legendre_sign(0x1337 ^ (u << 8) ^ (v << 1))
            t_uv = self._lfsr_sign(0xBEEF ^ (v << 9) ^ (u << 2))
            theta = self.gamma * g_micro * hJ * r_l * (s_uv * x_src + sigma_l * t_uv * x_dst)
            self._paulirot(theta=float(theta), word=word, wires=[wmap[u], wmap[v]])

    # ---------------------- permutation ----------------------
    def _permute_wires(self, wmap: List[int], layer: int) -> List[int]:
        n = self.n_qubits
        if n <= 1:
            return wmap
        # affine permutation j -> (a j + b) mod n with a co-prime to n
        for a_candidate in [3, 5, 7, 9, 11, 13, 17, 19]:
            if self._coprime(a_candidate, n):
                a = a_candidate
                break
        else:
            a = 1
        b = int(self._hash64(layer) % n)
        new_map = [0] * n
        for j in range(n):
            pi_j = (a * j + b) % n
            new_map[j] = wmap[pi_j]
        return new_map

    # ---------------------- main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PHI-4Echo-XYGate feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # logical-to-physical wire mapping (permutation without SWAPs)
        wmap: List[int] = list(range(self.n_qubits))

        for layer in range(self.layers):
            # Pass A
            self._pass_A(x=x, layer=layer, wmap=wmap)

            # Mixer A schedule: odd->CZ, even->XY
            mixerA_is_XY = (layer % 2 == 0)
            if mixerA_is_XY:
                self._xy_brickwork(layer=layer, wmap=wmap)
            else:
                self._cz_expander(wmap=wmap)

            # Echo around J (XY-gated only) with alternating sign across XY layers
            if mixerA_is_XY:
                # alternate +1/-1 across even layers to enforce zero-mean
                even_idx = layer // 2  # 0,0,1,1,2,2,... for layers 0..n
                eta = +1 if (even_idx % 2 == 0) else -1
            else:
                eta = 0

            # Pre-echo
            self._echo_pre(x=x, layer=layer, wmap=wmap, eta=eta)
            # J layer with pair-phased 4-sector schedule
            self._J_layer(x=x, layer=layer, wmap=wmap, mixerA_is_XY=mixerA_is_XY)
            # Post-echo
            self._echo_post(x=x, layer=layer, wmap=wmap, eta=eta)

            # Pass B
            self._pass_B(x=x, layer=layer, wmap=wmap)

            # Mixer B schedule: odd->XY, even->CZ
            mixerB_is_XY = (layer % 2 == 1)
            if mixerB_is_XY:
                self._xy_brickwork(layer=layer ^ 0xABC, wmap=wmap)  # decorrelate hash domain
            else:
                self._cz_expander(wmap=wmap)

            # Global H and logical permutation
            for j in range(self.n_qubits):
                qml.Hadamard(wires=wmap[j])
            wmap = self._permute_wires(wmap=wmap, layer=layer)
